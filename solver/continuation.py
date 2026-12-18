"""Local continuation estimate using only fields present in a public snapshot.

The game service needs neither the simulation lab nor an ML runtime. The two
tree ensembles are scored once per information set, never per hidden world.
"""
import json
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import native_backend as native

PATH=Path(__file__).resolve().parent/'models/public_v1.json'
MODEL_MODE=3
VERSION='public-forecast-v1'
BASIC=('carry','reload','stage3','load','repeat_n','repeat_draw','hp','dhp','maximum',
       'saw','dealer_turn','cuff','other_cuff','recover','other_recover','remaining',
       'live','front','second','certain','dealer_knows','dealer_knows_count','dealer_set',
       'front_known','front_bad','threat','opportunity','hp_diff','missing','other_missing')
NAMES=(*BASIC,*(f'{side}_{key}' for side in ('mine','theirs') for key in (*native.ITEMS,'total','draw')),
       *(f'{side}_offset_{key}' for side in ('mine','theirs') for key in native.ITEMS))
INDEX={key:i for i,key in enumerate(NAMES)}


def finite(x):
    x=float(x)
    if not math.isfinite(x) or abs(x)>1e6:
        raise ValueError('invalid model number')
    return x


def pack(fit):
    if fit['feature_version']!=VERSION or fit['feature_mode']!='public':
        raise ValueError('invalid feature version')
    result=native.Fit()
    result.bias=finite(fit['intercept'])
    if fit['type']=='logistic':
        if len(fit['weights'])!=native.FEATURES:
            raise ValueError('invalid weight count')
        result.weights[:]=list(map(finite,fit['weights']))
        return result
    if fit['type']!='hist_gradient_boosting':
        raise ValueError('unknown model kind')
    trees=fit['trees']
    if not 1<=len(trees)<=512:
        raise ValueError('invalid tree count')
    rows=[]
    starts=[]
    for tree in trees:
        root=len(rows)
        starts.append(root)
        if not 1<=len(tree)<=4096:
            raise ValueError('invalid node count')
        for i,node in enumerate(tree):
            if len(node)==2 and node[0]==1:
                rows.append(native.Split(finite(node[1]),-1,0,0))
                continue
            flag,col,threshold,left,right=node
            if (flag!=0 or any(type(k) is not int for k in (col,left,right))
                    or not 0<=col<native.FEATURES
                    or not i<left<len(tree) or not i<right<len(tree)):
                raise ValueError('invalid split')
            rows.append(native.Split(finite(threshold),col,root+left,root+right))
    result.nodes=(native.Split*len(rows))(*rows)
    result.roots=(native.I*len(starts))(*starts)
    result.size,result.trees=len(rows),len(trees)
    return result


def logit(fit,x):
    z=fit['intercept']
    if fit['type']=='logistic':
        for a,b in zip(fit['weights'],x,strict=True):
            z+=a*b
    else:
        for tree in fit['trees']:
            i=0
            while not tree[i][0]:
                _,col,threshold,left,right=tree[i]
                i=left if x[col]<=threshold else right
            z+=tree[i][1]
    return z


def logistic(z):
    exp=math.exp(-abs(z))
    return (1. if z>=0 else exp)/(1+exp)


# Estimated on development seeds 227001000..227002499 only. The exported
# ensemble learnt its continuation from a shallower policy. Correct its
# conditional odds at the longer horizon, never change a search score.
_CARRY_ODDS=math.exp(.4)


def goal_probability(score,death,carry):
    """Display estimate from a completed public policy, up to the next clear.

    The correction applies conditional on surviving this chamber. It cannot
    move certain wins or losses and never exceeds the survival probability.
    """
    if not (math.isfinite(score) and math.isfinite(death) and -1.e-7<=death<=1+1.e-7):
        raise ValueError('invalid completed forecast')
    alive=min(1.,max(0.,1.-death))
    p=(score+100.)/200.
    if not -1.e-7<=p<=alive+1.e-7:
        raise ValueError('forecast exceeds survival probability')
    p=max(0.,min(alive,p))
    if not carry or p==0. or p==alive:
        return p
    x=p*_CARRY_ODDS
    return min(alive,alive*x/(alive-p+x))


def inventory(pairs):
    counts=dict(pairs)
    return tuple(counts.get(key,0) for key in native.ITEMS)


def snapshot(group,stage):
    """Build a row without relying on a load counter or a quota ledger."""
    s=next(iter(group))[1]
    carry=s.stage_won or s.dealer_hp<=0
    reload=not carry and (s.load_boundary or not s.shells)
    view=SimpleNamespace(stage=stage,load=1,repeat_shells=0,repeat_draw=0,
        mine=inventory(s.my_items),theirs=inventory(s.dealer_items),
        my_quota=(),dealer_quota=(),hp=0 if carry else s.hp,
        dealer_hp=0 if carry else s.dealer_hp,max_hp=0 if carry else s.max_hp,
        sawed=not carry and (s.self_sawed or s.dealer_sawed))
    if carry or reload:
        return vector(view,carry=carry,reload=reload)
    return open_vector(group,s,view)


class PublicModel:
    """Probability of reaching the next inventory clear, in solver points."""
    def __init__(self,doc):
        if (doc.get('version')!='continuation-v1' or tuple(doc['features'])!=NAMES
                or doc['provenance'].get('input')!='public-snapshot'
                or len(NAMES)!=native.FEATURES):
            raise ValueError('unsupported public continuation model')
        self.doc=doc
        self.model=native.Forecast()
        self.model.mode=MODEL_MODE
        for name in ('boundary','open'):
            fit=pack(doc[name])
            # A model fitted on the full ledger cannot be substituted
            # silently for a snapshot-only model.
            used=({fit.nodes[i].feature for i in range(fit.size)} if fit.trees else
                  {i for i,w in enumerate(fit.weights) if w})
            if any(i in (3,4,5) or i>=52 for i in used):
                raise ValueError('model uses unsupported history features')
            setattr(self,name,fit)
            setattr(self.model,name,fit)

    def score(self,group,stage,bank=False):
        s=next(iter(group))[1]
        if s.player_dead or s.hp<=0:
            return -100.
        if (s.stage_won or s.dealer_hp<=0) and (stage!=3 or bank):
            return 100.
        # A final cash-out has the same horizon as a win that clears both bags.
        x=snapshot(group,1 if bank else stage)
        fit=self.doc['boundary' if x[0] or x[1] else 'open']
        return 200*logistic(logit(fit,x))-100


@lru_cache(maxsize=1)
def load():
    return PublicModel(json.loads(PATH.read_bytes()))



def vector(b, *, carry=False,reload=False,dealer=False,cuff=False,other_cuff=False,
           recover=False,other_recover=False,n=0,live=0.,front=0.,second=0.,
           certain=0,knows=0.,known_count=0.,target=0.):
    hit=1+int(b.sawed)
    x=[carry,reload,b.stage==3 and not carry,b.load,b.repeat_shells,b.repeat_draw,
       b.hp,b.dealer_hp,b.max_hp,b.sawed,dealer,cuff,other_cuff,recover,other_recover,
       n,live,front,second,certain,knows,known_count,target,
       bool(n and (front<=1e-9 or front>=1-1e-9)),
       front*dealer,front*dealer*(b.hp<=hit),front*(not dealer)*(b.dealer_hp<=hit),
       b.hp-b.dealer_hp,b.max_hp-b.hp,b.max_hp-b.dealer_hp]
    for bag in (b.mine,b.theirs):
        slots=8-sum(bag)
        draw=(min(slots,b.repeat_draw) if b.load==5 else sum(min(slots,k) for k in range(2,6))/4)
        x.extend((*bag,sum(bag),draw))
    for bag,ledger in ((b.mine,b.my_quota),(b.theirs,b.dealer_quota)):
        x.extend(q-h for h,q in zip(bag,ledger or bag))
    if len(x)!=len(NAMES):
        raise AssertionError('feature schema mismatch')
    # Bound floating-point parity across aggregation orders and tree thresholds.
    return [int(t) if type(t) is not float else round(t,8) for t in x]


def open_vector(group,s,b):
    from search import world_order
    n=s.shells
    probs=[0.]*n
    knows=known_count=target=0.
    for p,w,m in sorted(group,key=world_order) if len(group)>1 else group:
        if m.ordered or m.player_order or m.dealer_order:
            raise ValueError('no physical information allowed')
        q=p/len(w.beliefs)
        for seq in w.beliefs:
            for i,v in enumerate(seq):
                if v:probs[i]+=q
        positions={i for i,_ in m.known_positions}
        if m.known_shell is not None:positions.add(0)
        knows+=p*(0 in positions)
        known_count+=p*len(positions)
        target+=p*(m.target is not None)
    return vector(b,dealer=not s.player_turn,cuff=s.self_cuffed,other_cuff=s.dealer_cuffed,
                  recover=s.self_recovering,other_recover=s.dealer_recovering,
                  n=n,live=sum(probs),front=probs[0],second=probs[1] if n>1 else 0.,
                  certain=sum(p<=1e-9 or p>=1-1e-9 for p in probs),
                  knows=knows,known_count=known_count,target=target)


