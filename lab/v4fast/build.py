"""Compile V4 with a shared root/subtree ranking, isolated from the live V4 build."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from lab.v4 import build as base
import native_backend as nb

HERE=Path(__file__).resolve().parent
original=base.generated


def change(s, old, new, count=1):
    if s.count(old)!=count:
        raise ValueError(f'V4 source mismatch: {old!r} occurs {s.count(old)} times')
    return s.replace(old,new)


def section(s, start, end, new):
    i=s.index(start)
    j=s.index(end,i+len(start))
    return s[:i]+new+s[j:]


def exact(s):
    # No horizon cutoffs in the exhaustive solver. Carry every probability
    # through local, paired, shared and dealer caches, before choosing a plan.
    s=section(s,'    // Comparison never reads','    // Trace is run only',
              '    using Score=policy::Timed;\n')
    s=change(s,'struct Traced : Result','struct Traced : Score')
    s=change(s,'Result::add(p,child);','Score::add(p,child);')
    s=change(s,'        double value,cost;','        Score score;')
    s=change(s,'return {value,cost};','return score;')
    s=change(s,'sizeof(Row)==24','sizeof(Row)==sizeof(Score)+8')
    s=change(s,'sizeof(Joint)==40','sizeof(Joint)==sizeof(Row)+sizeof(Score)')
    for x in ('r','score'):
        s=change(s,f',{x}.value,{x}.cost',f',{x}',2)
    s=change(s,'out.cost==r->cost && out.value==r->value',
             'same(out,r->score)')
    s=change(s,'out[j].cost==score.cost && out[j].value==score.value','same(traced,score)')
    s=section(s,'    template<bool Trace> Rating<Trace> endpoint','    Private &belief(','''
    static bool same(const Score &a,const Score &b) {
        return a.elapsed==b.elapsed && a.cost==b.cost && a.value==b.value && a.win==b.win &&
               a.death==b.death && a.reload==b.reload && a.unknown==b.unknown;
    }
    template<bool Trace> Rating<Trace> endpoint(Position p,Id h) {
        double v=utility(p,h),mass=1.;
        if (!s.cfg.forecast && !counts && s.groups[h].multi!=NONE) {
            Sum z,m;
            s.each(h,[&](const World &,double q){z+=q*v;m+=q;});
            v=z; mass=m;
        }
        return finish(p,v,mass);
    }
''')
    for target in ('out','r','one.cost=two'):
        old=target+'.cost=.01+(a>=TAKE?2:a>=OWN?1:0);'
        lhs=target.replace('.cost','.elapsed')
        s=change(s,old,old+' '+lhs+'.elapsed=policy::player_cost(a,s.cfg.clear_win);')
    s=change(s,'        auto advance=[&](Position child,const Reply &r) {','''
        const Position parent=p;
        auto elapsed=[&](Position child,double prob) {
            out.elapsed+=prob*policy::dealer_cost(
                mine.bag[parent.mine].size-mine.bag[child.mine].size,
                theirs.bag[parent.theirs].size-theirs.bag[child.theirs].size,
                parent.hp-child.hp,parent.dhp-child.dhp,child.has(TURN)||child.done(),s.cfg.clear_win);
        };
        auto advance=[&](Position child,const Reply &r) {
            elapsed(child,r.p);''')
    for line in ['cached_reply_score(child,h,ply+1,r.id())','row->result()']:
        s=change(s,f'out.add(r.p,{line});',f'elapsed(child,r.p);\n                                out.add(r.p,{line});')
    # An incomplete action may only be pruned if it cannot reach even
    # the lower edge of the band (max possible width .76 at utility 130).
    s=change(s,'Score best,double cap,Score &r','double top,double cap,Score &r')
    s=change(s,'+1.e-6<best.value','+.760001<top')
    s=section(s,'    struct Best {','    bool pair_commits=', '    using Best=policy::Choices<Score>;\n')
    s=change(s,'        long long ceiling=static_cast<long long>(cap)*100000000LL;\n','',2)
    s=change(s,',i,ceiling);',',i);',3)
    for key in ('base','used'):
        s=change(s,'if ('+key+'.action &&','if ('+key+'.size &&')
        s=change(s,'+1.e-6<'+key+'.score.value','+.760001<'+key+'.top')
    s=section(s,'        require(used.action && deferred>=0);','    Score evaluate(','''
        require(deferred>=0);
        int ui=used.pick(s.cfg.clear_win);
        Score commit=used.rows[ui];
        commit.cost+=1.01;
        commit.elapsed+=policy::player_cost(OWN+SAW,s.cfg.clear_win);
        base.offer(commit,OWN+SAW,deferred);
        int bi=base.pick(s.cfg.clear_win);
        publish(key,hash,base.rows[bi],base.action[bi],&used.rows[ui],used.action[ui]);
        if (second) *second=used.rows[ui];
        return base.rows[bi];
    }
''')
    s=section(s,'            long long best_key=','        }\n        save(key,hash,best,chosen);','''
            policy::Choices<Score> choices;
            double cap=s.cfg.clear_win || s.cfg.forecast?100.:130.;
            for (;actions;actions&=actions-1) {
                int i=__builtin_ctz(actions),a=to_action(i);
                auto span=outcomes(p,h,a);
                if ((info.inert&(1<<a)) && (a!=OWN+CIG || p.hp==s.cfg.max_hp)) continue;
                Score row;
                if (counts && choices.size && span.end-span.first>1) {
                    if (!competitive(p,a,span,ply,choices.top,cap,row)) continue;
                } else row=player_q<false>(p,a,span,ply);
                choices.offer(row,a,i);
            }
            int i=choices.pick(s.cfg.clear_win);
            chosen=choices.action[i];best=choices.rows[i];
''')
    return s


def kernel(s):
    s=change(s,'#include "forecast.hpp"','#include "forecast.hpp"\n#include "ranking.hpp"')
    s=change(s,'out.cost=.01+(action>=TAKE?2:action>=OWN?1:0);',
             '{out.cost=.01+(action>=TAKE?2:action>=OWN?1:0); out.elapsed=policy::player_cost(action,cfg.clear_win);}')
    s=change(s,'            out.add(e.p,value(e.child,depth-int(!free_step)));','''
            if (!action) {
                const auto &before=groups[id].w;
                out.elapsed+=e.p*policy::dealer_cost(total(before.mine)-total(w.mine),
                    total(before.theirs)-total(w.theirs),before.hp-w.hp,before.dhp-w.dhp,
                    w.has(TURN)||w.done(),cfg.clear_win);
            }
            out.add(e.p,value(e.child,depth-int(!free_step)));''')
    s=section(s,'            long long best_key=','        } else {\n            best.result=q(id,DEALER,depth);','''
            policy::Choices<Result> choices;
            for (int i=0;i<actions.n;++i) {
                int a=actions.values[i];
                if (!(mask&(1<<a))) choices.offer(q(id,a,depth),a,i);
            }
            int i=choices.pick(cfg.clear_win);
            best.result=choices.rows[i];best.best=choices.action[i];
''')
    split=s.index('    void layer(')
    s=s[:split].replace('Result','policy::Timed')+s[split:]
    return s+'''
API int bs_fast_order(const Result *q,int n,int clear,const int *proof,int *idx) {
    if(!q || !proof || !idx || n<=0 || n>MAX_ACTIONS) return BAD_INPUT;
    return guarded([&] {
        double top=-1e100;
        for(int i=0;i<n;++i) { idx[i]=i; top=std::max(top,q[i].value); }
        std::sort(idx,idx+n,[&](int a,int b) {
            return policy::prefer(q[a],a,q[b],b,top,clear,proof[a],proof[b]);
        });
    });
}
'''


def generated():
    src=original()
    src['ranking.hpp']=(HERE/'ranking.hpp').read_bytes()
    for k,fn in [('exact.hpp',exact),('kernel.cpp',kernel)]:
        src[k]=fn(src[k].decode('utf8')).encode('utf8')
    return src


def identity():
    with patch.object(base,'generated',generated):
        return base.identity()


@lru_cache(maxsize=1)
def library():
    with patch.object(base,'generated',generated):
        lib=base.library.__wrapped__()
    lib.bs_fast_order.argtypes=[nb.P(nb.Result),nb.I,nb.I,nb.P(nb.I),nb.P(nb.I)]
    lib.bs_fast_order.restype=nb.I
    return lib


if __name__=='__main__':
    with patch.object(base,'generated',generated):
        print(base.compile_kernel(),flush=True)
    print(identity(),library().bs_value_build())
