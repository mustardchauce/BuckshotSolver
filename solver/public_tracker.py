"""Condition persistent hidden-world hypotheses using ONLY visible actions/outcomes.

Large inventory priors remain sampled. No hidden request field is inspected.
An incompatible observation is an explicit error, never an invisible reset.
"""
import time,json
from collections import Counter,defaultdict
from search import canonical, item_name, from_request, dealer_order_model
from buckshot_don.strong_rule.planning import apply_player_action, bag_from_dict
from buckshot_don.strong_rule.private_belief import memory_after_player_action


class PublicTrackingError(ValueError):
    """The client's public snapshot cannot be reconciled with the tracker's reconstruction.

    Every raise site below used to be a bare ValueError, which solver/server.py turns into a
    generic HTTP 400 -- indistinguishable from a malformed request, with nothing recorded about
    WHICH reconciliation failed. For example, the public checkpoint may disagree with the model.

    The error stays an error -- this tracker never resets itself on a conflict (see the module
    docstring). What changes is that the client now gets a machine-readable `reason`, and that the
    service offers (and records) an EXPLICIT rebuild: send the same snapshot with
    `reset_tracking`, and the retained history plus the derived private memory are dropped.
    """

    def __init__(self,reason,message):
        super().__init__(message)
        self.reason=reason


def segments(events):
    rows=[]; pending=None
    for e in events:
        kind=e['kind'];args=e['args']
        if kind in ('player_item','dealer_item'):
            actor=kind.split('_')[0];item=item_name(args[0])
            if item=='ADRENALINE':
                pending=actor
                continue
            action={'type':'USE_ITEM','item':item}
            if len(args)>1 and args[1]:
                if pending!=actor: raise ValueError('Public history missing adrenaline start')
                action={'type':'USE_ITEM','item':'ADRENALINE','steal':item}
                pending=None
            rows.append([actor,action,[]])
        elif kind=='player_cancel':
            if pending=='player': rows.append(['player',{'type':'USE_ITEM','item':'ADRENALINE'},[]])
            pending=None
        elif kind in ('player_shoot','dealer_shoot'):
            rows.append([kind.split('_')[0],{'type':'SHOOT','target':'SELF' if args[0]=='self' else 'OPPONENT'},[]])
        elif kind in ('pop','reveal') and rows:
            rows[-1][2].append((kind,args))
    if pending: raise ValueError('Public history has unfinished adrenaline action')
    return rows

def advance(group, actor, action, evidence, predictor, deadline):
    out=[]
    for w,s,m in group:
        if time.perf_counter()>deadline: raise PublicTrackingError('budget_exceeded','Public tracking budget exceeded; retained previous history')
        if s.player_turn != (actor=='player'): continue
        if actor=='player':
            raw=[(t.probability,t.state,memory_after_player_action(m,action,t.observation),t.observation)
                 for t in apply_player_action(s,action)]
        else:
            raw=[]
            prepared=predictor._prepare_memory(s,m)
            effective=action.get('steal') or action.get('item')
            for pa,item,source in predictor._action_cases(s,prepared):
                if action['type']=='SHOOT':
                    if item!='SHOOT' or source!=action['target']:continue
                    raw.extend((pa*p,ns,nm,label) for p,ns,nm,label,_ in predictor._shoot(s,prepared,source))
                elif item==effective and source==('steal' if action.get('steal') else 'own'):
                    raw.extend((pa*p,ns,nm,label) for p,ns,nm,label in predictor._use_item(s,prepared,item,source))
        for p,ns,nm,label in raw:
            good=True
            for kind,args in evidence:
                shell=1 if str(args[-1])=='live' else 0
                if kind=='pop':good &= bool(s.beliefs and s.beliefs[0] and s.beliefs[0][0]==shell)
                else:
                    pos=int(args[0])
                    good &= bool(ns.beliefs and 0<=pos<len(ns.beliefs[0]) and ns.beliefs[0][pos]==shell)
                    if action.get('steal',action.get('item'))=='BURNER_PHONE':
                        good &= label==f'phone[{pos}]={shell}'
            if good:out.append((w*p,ns,nm))
    if not out:raise PublicTrackingError('action_disagrees','Public action disagrees with retained model hypotheses; inspect replay')
    return canonical(out)

class PublicTracker:
    def __init__(self):self.sessions={};self.checkpoints={}

    def prepare(self,req):
        deadline=time.perf_counter()+4.0
        solver,initial=from_request(req)
        if req.get('mode','public')!='public' or not req.get('session'): return solver,initial,{'status':'no_session'}
        key=str(req['session'])
        load_id=int(req.get('load_id',0))
        history=req.get('history',[])
        fingerprint=json.dumps(req['public'],sort_keys=True)
        if len(history)>16384:raise PublicTrackingError('history_too_long','Public history too long')
        # Explicit rebuild, offered by the service after a tracking conflict (server.py answers 409
        # with `tracking_reset_available`) and only ever performed when the client ASKS for it:
        # the retained history, the derived group and the private item/shell memory are dropped,
        # and the client's own public snapshot becomes the new starting point. The mid-load guard
        # below is skipped on purpose -- it exists to stop a FRESH session from guessing lost
        # history, and here the client is deliberately replacing that history.
        reset=bool(req.get('reset_tracking'))
        if reset:
            self.sessions.pop(key,None);self.checkpoints.pop(key,None)
        old=None if reset else self.sessions.get(key)
        if old is None:
            last_load=max((i for i,e in enumerate(history) if e['kind']=='load'),default=-1)
            if not reset and any(e['kind'] in ('player_item','dealer_item','player_shoot','dealer_shoot') for e in history[last_load+1:]):
                raise PublicTrackingError('started_mid_load','Tracking started mid-load; wait for next load instead of guessing lost history')
            # Initialize once; later updates preserve orders and private memory.
            info={'status':'rebuilt' if reset else 'initialized','order_prior':'sampled if more than 128 distinct orders',
                  'history_conditioned':False,'worlds':len(initial),'tracking_reset':reset}
            self.sessions[key]=(list(history),initial,info,load_id)
            self.checkpoints[key]=fingerprint
            if len(self.sessions)>12:
                expired=next(iter(self.sessions));self.sessions.pop(expired);self.checkpoints.pop(expired,None)
            return solver,initial,info
        previous,group,info,old_load=old
        if history[:len(previous)]!=previous:raise PublicTrackingError('history_changed','Public history changed; refusing silent reset')
        if history==previous:
            if self.checkpoints[key]!=fingerprint:raise PublicTrackingError('state_changed_without_action','Public state changed without recorded action')
            # `tracking_reset` describes THIS response, not the session: a repeat of the snapshot
            # that was just rebuilt did not rebuild anything.
            return solver,group,dict(info,tracking_reset=False)
        recent=history[len(previous):]
        if old_load!=load_id:
            loads=[i for i,e in enumerate(recent) if e['kind']=='load']
            if len(loads)!=1:raise PublicTrackingError('missed_load_checkpoints','Missed load checkpoints; cannot reconstruct public history')
            boundary=loads[0]
            for actor,action,evidence in segments(recent[:boundary]):
                group=advance(group,actor,action,evidence,solver.predictor,deadline)
            group=rebase(group,initial,req['public'],solver.predictor,
                         any(e['kind']=='clear_items' for e in recent[:boundary]),
                         dealer_order_model(req))
            recent=recent[boundary+1:]
        for actor,action,evidence in segments(recent):
            group=advance(group,actor,action,evidence,solver.predictor,deadline)
        public=req['public'];seqs={tuple(x) for x in public['beliefs']}
        mine=bag_from_dict(Counter(item_name(x) for x in public.get('items',[])))
        theirs=bag_from_dict(Counter(item_name(x) for x in public.get('dealer_items',[])))
        matched=[(p,s,m) for p,s,m in group if s.hp==public['hp'] and s.dealer_hp==public['dealer_hp']
                 and s.my_items==mine and s.dealer_items==theirs and s.player_turn
                 and s.beliefs[0] in seqs and s.self_sawed==bool(public.get('sawed'))
                 and s.self_cuffed==bool(public.get('self_cuffed')) and s.dealer_cuffed==bool(public.get('dealer_cuffed'))
                 and s.self_recovering==bool(public.get('self_recovering')) and s.dealer_recovering==bool(public.get('dealer_recovering'))]
        if not matched:raise PublicTrackingError('checkpoint_disagrees','Public checkpoint disagrees with model; inspect replay')
        group=canonical(matched)
        info={'status':'conditioned','order_prior':'sampled if more than 128 distinct orders',
              'history_conditioned':True,'worlds':len(group),'tracking_reset':False}
        self.sessions[key]=(list(history),group,info,load_id)
        self.checkpoints[key]=fingerprint
        return solver,group,info

def rebase(group,initial,public,predictor,cleared,model=None):
    """Keep surviving order, append uncertain newly dealt items; reset shell memory.

    Bounded weighted order particles remain an approximation, never hidden truth.
    """
    from search import DEFAULT_DEALER_ORDER_MODEL
    new_state=next(iter(initial))[1]
    memories=defaultdict(float)
    for p,s,m in group:memories[m]+=p
    result=defaultdict(float)
    if (DEFAULT_DEALER_ORDER_MODEL if model is None else model)=='uniform':
        # Nothing to carry across the reload: the order is not tracked at all, so the new
        # magazine simply resets the private shell memory and re-reads the bag from the
        # public checkpoint. Keeping the ordered bookkeeping here would reintroduce exactly
        # the order hypotheses this model exists to avoid.
        cigarettes=Counter(item_name(x) for x in public['dealer_items']).get('CIGARETTE',0)
        for m,w in memories.items():
            result[m.replace(ordered=False,dealer_order=(),player_order=(),known_positions=(),
                known_shell=None,target=None,using_medicine=False,using_handsaw=False,
                previous_scan_cigs=cigarettes>0,previous_scan_cigs_count=cigarettes)]+=w
        seqs=sorted({tuple(x) for x in public['beliefs']})
        return canonical((w/len(seqs),new_state.replace(beliefs=(seq,)),m) for m,w in result.items() for seq in seqs)
    for m,w in memories.items():
        d=() if cleared else m.dealer_order
        own=() if cleared else m.player_order
        dc=Counter(item_name(x) for x in public['dealer_items'])
        pc=Counter(item_name(x) for x in public['items'])
        dc.subtract(d);pc.subtract(own)
        if any(c<0 for c in dc.values()) or any(c<0 for c in pc.values()):continue
        delta=new_state.replace(dealer_items=bag_from_dict(dc),my_items=bag_from_dict(pc))
        for h in predictor.initial_private_hypotheses(delta,max_orders=32):
            old_count=m.previous_scan_cigs_count
            if old_count is None:old_count=int(bool(m.previous_scan_cigs))
            scan_count=(0 if cleared else old_count)+dc.get('CIGARETTE',0)
            nm=m.replace(dealer_order=d+h.memory.dealer_order,player_order=own+h.memory.player_order,
                known_positions=(),known_shell=None,target=None,using_medicine=False,using_handsaw=False,
                previous_scan_cigs=scan_count>0,previous_scan_cigs_count=scan_count)
            result[nm]+=w*h.probability
    if not result:raise ValueError('Reload inventory disagrees with retained order hypotheses')
    rows=sorted(result.items(),key=lambda x:repr(x[0]))
    if len(rows)>128:
        # Deterministic weighted stratification, rather than replacing all old orders.
        total=sum(w for m,w in rows);chosen=defaultdict(float);i=0;edge=rows[0][1]
        for j in range(128):
            point=(j+.5)*total/128
            while point>edge and i<len(rows)-1:i+=1;edge+=rows[i][1]
            chosen[rows[i][0]]+=1/128
        rows=list(chosen.items())
    seqs=sorted({tuple(x) for x in public['beliefs']})
    return canonical((w/len(seqs),new_state.replace(beliefs=(seq,)),m) for m,w in rows for seq in seqs)
