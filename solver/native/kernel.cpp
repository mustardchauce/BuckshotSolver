#include "forecast.hpp"

namespace bs {
// A state reached by commuting actions often reappears just beyond the
// Python FIFO window. Keep cached results on this state, tracking exact
// and depth-limited entries separately. A lookup never trusts a hash.
struct Entry {
    Result result;
    Id next=NONE;
    std::uint8_t best=0, depth=0;
    bool complete=false;
};
class Solver : public Estimator {
    friend class FullSearch;
    Pool<Entry> cache;
    Id free_slot=NONE;
    Id exact_count=0, memo_count=0;
    struct Ticket {Id group,slot,serial;};
    std::deque<Ticket> recent, finished;
    Id serial=0;
    const Entry *find(Id id,int depth) {
        for (Id r=groups[id].cached;r!=NONE;r=cache[r].next) {
            auto &e=cache[r];
            if (e.complete || e.depth==depth) return &e;
        }
        return nullptr;
    }
    void release(Id *ref) {
        Id old=*ref;
        *ref=cache[old].next;
        cache[old].next=free_slot;
        free_slot=old;
        --memo_count;
    }
    void expire(std::deque<Ticket> &queue) {
        Ticket t=queue.front();
        queue.pop_front();
        Id *r=&groups[t.group].cached;
        while (*r!=t.slot) {
            require(*r!=NONE);
            r=&cache[*r].next;
        }
        release(r);
    }
    void save(Id id,int depth,Entry e) {
        auto &head=groups[id].cached;
        e.depth=std::uint8_t(depth);
        if (e.complete) ++exact_count;
        if (cfg.deep) {
            // This is an explicit high-budget experiment. Retaining fuller
            // solutions across iterations can change a truncated layer.
            int kept=e.complete ? 0 : (memo_count<Id(cfg.memo_limit)*5 ? 2 : 1);
            Id *tail=&head;
            while (*tail!=NONE && kept-->0) tail=&cache[*tail].next;
            while (*tail!=NONE) release(tail);
        } else {
            // Match BOTH Python FIFO windows. Every store ages the depth
            // memo, only fully explored stores age the exact table. An exact
            // row outlives its depth copy, so it only needs one physical slot.
            ++serial;
            if (!recent.empty() && recent.front().serial+Id(cfg.memo_limit)<=serial)
                expire(recent);
            if (exact_count>Id(cfg.memo_limit)) {expire(finished); --exact_count;}
        }
        e.next=head;
        if (free_slot==NONE) head=cache.push(e);
        else {
            head=free_slot;
            free_slot=cache[free_slot].next;
            cache[head]=e;
        }
        ++memo_count;
        if (!cfg.deep) (e.complete?finished:recent).push_back({id,head,serial});
    }
    std::unordered_map<Id,bool> safe;
    int proof_nodes=0, proof_limit=0;
    std::array<std::array<Line,MAX_PREVIEW>,MAX_ACTIONS> previews{};
    std::array<int,MAX_ACTIONS> lengths{};
    std::array<Ledger,MAX_ACTIONS> ledgers{};
    std::unordered_map<U64,double> price;
    double items(U64 bag) {
        auto found=price.find(bag);
        if (found!=price.end()) return found->second;
        Sum points;
        for (int i=0;i<SLOTS;++i) points+=cfg.prices[i]*count(bag,i);
        price.emplace(bag,double(points));
        return double(points);
    }
    double heuristic(const World &w) {
        if (w.has(DEAD) || w.hp==0) return -100.;
        bool won=w.has(WIN) || !w.dhp;
        if (won && cfg.clear_win) return 100.;
        if (boundary && w.done()) {
            double value=boundary(w.hp,w.dhp,won,w.has(SAW_P|SAW_D),
                                  w.mine,w.theirs,w.my_delta,w.dealer_delta);
            if (!std::isfinite(value)) throw Abort{ERROR};
            return won?100.+std::clamp(value,-9.,30.):std::clamp(value,-90.,90.);
        }
        int mine=total(w.mine), theirs=total(w.theirs);
        double value=won ? 0. : cfg.hp_unit*w.hp-cfg.dhp_unit*w.dhp;
        value+=cfg.unit_p*items(w.mine)/cfg.mean+cfg.reserve*mine;
        if (cfg.option && count(w.mine,MED)) {
            double face=cfg.unit_p*cfg.prices[MED]/cfg.mean;
            double option=(!won && std::min(int(w.hp),cfg.max_hp-2)>1)?cfg.hp_unit*.5:0.;
            if (option>face || option<=0.) value+=option-face;
        }
        value-=cfg.unit_d*items(w.theirs)/cfg.mean;
        if (cfg.deal_on && w.done()) {
            value+=(cfg.unit_p+cfg.reserve)*cfg.deal[mine];
            value-=cfg.unit_d*cfg.deal[theirs];
        }
        if (won) return 100.+std::clamp(value,-9.,30.);
        value+=5*w.has(CUFF_D)-5*w.has(CUFF_P);
        if (!w.has(TURN) && w.support) {
            const auto &s=support[w.support];
            value-=6.*(double(s.current_live)/s.size);
        }
        return std::clamp(value,-90.,90.);
    }
    Result leaf(Id id,bool cutoff) {
        auto &g=groups[id];
        if (cfg.forecast && (cfg.forecast->mode!=2 || !cutoff)) {
            if (std::isnan(g.hint)) g.hint=forecast(g.w,id);
            else if (!cutoff) ++stats.hits;
            return {g.hint,0.,double(g.w.has(WIN)),double(g.w.has(DEAD)),
                    double(g.w.has(RELOAD)),double(cutoff)};
        }
        // All members agree on terminal flags. A multi-world group may
        // have different public priors per member and rounded probability mass.
        if (g.multi!=NONE) {
            Sum mass, v;
            each(id,[&](const World &w,double p){mass+=p;v+=p*heuristic(w);});
            return {double(v),0.,g.w.has(WIN)?double(mass):0.,
                    g.w.has(DEAD)?double(mass):0.,g.w.has(RELOAD)?double(mass):0.,double(cutoff)};
        }
        if (std::isnan(g.hint)) g.hint=heuristic(g.w);
        else if (!cutoff) ++stats.hits;
        return {g.hint,0.,double(g.w.has(WIN)),double(g.w.has(DEAD)),
                double(g.w.has(RELOAD)),double(cutoff)};
    }
    Result q(Id id,int action,int depth) {
        Result out;
        if (action) out.cost=.01+(action>=TAKE?2:action>=OWN?1:0);
        auto range=branch(id,action);
        for (Id i=range.first;i<range.end;++i) {
            Edge e=edges[i];
            auto &w=groups[e.child].w;
            bool free_step=action==DEALER && cfg.fold && (w.has(TURN)||w.done());
            out.add(e.p,value(e.child,depth-int(!free_step)));
        }
        return out;
    }
    Result value(Id id,int depth) {
        if (stats.nodes>=unsigned(cfg.node_limit)) throw Abort{NODE_LIMIT};
        check_clock();
        auto &w=groups[id].w;
        if (w.done()) return leaf(id,false);
        if (auto e=find(id,depth)) {
            ++stats.hits;
            if (!e->complete) ++stats.cutoffs;
            return e->result;
        }
        if (!depth) {++stats.cutoffs;return leaf(id,true);}
        ++stats.nodes;
        U64 before=stats.cutoffs;
        Entry best{};
        if (w.has(TURN)) {
            auto actions=legal(w);
            int mask=excluded(id);
            long long best_key=std::numeric_limits<long long>::min();
            for (int i=0;i<actions.n;++i) {
                int a=actions.values[i];
                if (mask&(1<<a)) continue;
                auto row=q(id,a,depth);
                // Equal rounded scores and costs preserve enumeration order.
                long long rank=decimal_units(row.value,100000000ULL);
                if (rank>best_key || (rank==best_key && cost_rank(row.cost)<cost_rank(best.result.cost))) {
                    best_key=rank; best.result=row; best.best=a;
                }
            }
        } else {
            best.result=q(id,DEALER,depth);
        }
        best.complete=stats.cutoffs==before;
        save(id,depth,best);
        return best.result;
    }
    void save_preview(int a,int depth) {
        int length=0;
        Id id=root;
        int move=a;
        while (length<MAX_PREVIEW-1 && depth>1) {
            auto r=branch(id,move);
            if (r.end-r.first!=1) break;
            id=edges[r.first].child;
            auto &w=groups[id].w;
            if (w.done() || !w.has(TURN)) break;
            --depth;
            const Entry *entry=find(id,depth);
            if (!entry || !entry->best) break;
            move=entry->best;
            previews[a][length++]={entry->result,move,0};
        }
        lengths[a]=length;
    }
    bool all_safe(Id id,int action) {
        auto r=branch(id,action);
        for (Id i=r.first;i<r.end;++i) if (!visit(edges[i].child)) return false;
        return true;
    }
    bool visit(Id id) {
        auto hit=safe.find(id);
        if (hit!=safe.end()) return hit->second;
        if (++proof_nodes>proof_limit) throw Abort{NODE_LIMIT};
        check_clock();
        auto &w=groups[id].w;
        bool answer=false;
        if (w.done()) answer=!w.has(DEAD) && w.hp>0;
        else if (w.has(TURN)) {
            auto acts=legal(w);
            for (int i=0;i<acts.n;++i)
                if (all_safe(id,acts.values[i])) {answer=true;break;}
        } else answer=all_safe(id,DEALER);
        safe.emplace(id,answer);
        return answer;
    }
    void validate_actions(const int *actions,int n) {
        require(n>0 && n<=MAX_ACTIONS);
        auto allowed=legal(groups[root].w);
        int mask=0;
        for (int i=0;i<allowed.n;++i) mask|=1<<allowed.values[i];
        for (int i=0;i<n;++i) {
            int a=actions[i];
            require(a>0 && a<MAX_ACTIONS && (mask&(1<<a)));
            mask&=~(1<<a);
        }
    }
public:
    Solver(const Config &cfg,const Input *x,int n,Cancel cb,BoundaryFn fn)
        :Estimator(cfg,x,n,cb,fn) {}
    void root_features(double *x) {
        auto a=features(groups[root].w,root);
        std::copy_n(a.x,FEATURES,x);
    }
    void layer(int depth,int *actions,int n,double seconds,Result *out) {
        require(depth>=1 && depth<=100);
        validate_actions(actions,n);
        start_budget(seconds);
        for (int i=0;i<n;++i) out[i]=q(root,actions[i],depth);
        // The published policy must never come from a partially explored layer.
        for (int i=0;i<n;++i) save_preview(actions[i],depth);
    }
    int ledger(int action,double *out,int capacity) const {
        if (action<=0 || action>=MAX_ACTIONS || capacity!=Ledger::N) return 0;
        std::copy_n(ledgers[action].x,Ledger::N,out);
        return Ledger::N;
    }
    int preview(int action,Line *lines) const {
        if (action<=0 || action>=MAX_ACTIONS) return 0;
        int count=lengths[action];
        std::copy_n(previews[action].data(),count,lines);
        return count;
    }
    void proof(int *actions,int n,double seconds,int limit,int *out) {
        validate_actions(actions,n);
        proof_nodes=0; proof_limit=limit;
        start_budget(seconds);
        for (int i=0;i<n;++i) out[i]=all_safe(root,actions[i]);
    }
    int proof_count() const {return proof_nodes;}
    Stats counters() const {
        Stats out=stats;
        out.groups=groups.size; out.edges=edges.size;
        out.exact=exact_count; out.memo=memo_count;
        out.distributions=distribution_count(); out.members=member_count();
        return out;
    }
};

template<class F> int guarded(F run) noexcept {
    try {run();return OK;}
    catch (const Abort &e) {return e.reason;}
    catch (const std::bad_alloc &) {return MEMORY_LIMIT;}
    catch (...) {return ERROR;}
}
} // namespace bs

#include "exact.hpp"

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using namespace bs;
API int bs_abi(int *sizes) {
    sizes[0]=sizeof(Input); sizes[1]=sizeof(Config); sizes[2]=sizeof(Result);
    sizes[3]=sizeof(Line); sizes[4]=sizeof(Stats);
    sizes[5]=sizeof(Split); sizes[6]=sizeof(Fit); sizes[7]=sizeof(Forecast);
    return 4;
}
API int bs_ledger(Solver *s,int action,double *out,int capacity) {
    return s->ledger(action,out,capacity);
}
API int bs_features(Solver *s,double *out) {return guarded([&]{s->root_features(out);});}
API int bs_create(const Config *cfg, const Input *input, int n, Cancel cb,
                  BoundaryFn fn,Solver **ptr) {
    return guarded([&]{*ptr=new Solver(*cfg,input,n,cb,fn);});
}
API int bs_layer(Solver *s,int depth,int *actions,int n,double seconds,Result *out,Stats *stats) {
    int status=guarded([&]{s->layer(depth,actions,n,seconds,out);});
    *stats=s->counters(); return status;
}
API int bs_exact(Solver *s,const Input *inputs,int count,int *actions,int n,
                 double seconds,Result *out,Stats *stats,int threads) {
    return guarded([&]{
        require(threads>=1 && threads<=16);
        if (threads>1) {
            FullSearch::run_many(*s,inputs,count,actions,n,seconds,out,*stats,threads);
            return;
        }
        FullSearch pass(*s);
        try {pass.run(actions,n,seconds,out);}
        catch (...) {*stats=pass.counters();throw;}
        *stats=pass.counters();
    });
}
API int bs_preview(Solver *s,int action,Line *lines) {return s->preview(action,lines);}
API int bs_proof(Solver *s,int *actions,int n,double seconds,int limit,int *out,int *visits) {
    int status=guarded([&]{s->proof(actions,n,seconds,limit,out);});
    *visits=s->proof_count();return status;
}
API void bs_destroy(Solver *s) {delete s;}
