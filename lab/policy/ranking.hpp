#pragma once

// The service, checkpoint verifier, depth-limited search and full search
// all call this comparator. The band is defined from the GLOBAL best score,
// not the last winning pair (pairwise epsilon comparisons are not transitive).
namespace bs {
namespace policy {
template<class S> inline bool solved(const S &s) {
    // A saturated boundary estimate (or a display rounded to 100%) is NOT a proof.
    return s.win>0.999999999 && s.reload==0 && s.death==0 && s.unknown==0;
}
// Keep item cost and time independent, even through mixed subtrees.
// Expose seconds to the root only on fully resolved clearing wins.
struct Timed {
    double value=0.,cost=0.,win=0.,death=0.,reload=0.,unknown=0.,elapsed=0.;
    void add(double p,const Timed &r) {
        value+=p*r.value; cost+=p*r.cost; win+=p*r.win; death+=p*r.death;
        reload+=p*r.reload; unknown+=p*r.unknown; elapsed+=p*r.elapsed;
    }
    operator Result() const {
        return {value,elapsed>0. && solved(*this) ? elapsed : cost,win,death,reload,unknown};
    }
};
template<class S> inline bool prefer(const S &a,int ai,const S &b,int bi,double top,bool clear,int proofA=0,int proofB=0) {
    if (clear) {
        const bool sa=solved(a),sb=solved(b);
        if (sa!=sb) return sa;
        if (sa) {
            const auto x=cost_rank(static_cast<Result>(a).cost),y=cost_rank(static_cast<Result>(b).cost);
            return x==y ? ai<bi : x<y;
        }
    }
    const double band=0.5+0.002*std::abs(top);
    const bool ca=top-a.value<=band,cb=top-b.value<=band;
    if (ca!=cb) return ca;
    if (ca) {
        const auto ad=decimal_units(a.death,1000000),bd=decimal_units(b.death,1000000);
        if (ad!=bd) return ad<bd;
        if (proofA!=proofB) return proofA>proofB;
        const auto aw=decimal_units(a.win,1000000),bw=decimal_units(b.win,1000000);
        if (aw!=bw) return aw>bw;
        const auto au=decimal_units(a.unknown,1000000),bu=decimal_units(b.unknown,1000000);
        if (au!=bu) return au<bu;
    }
    const auto x=decimal_units(a.value,100000000),y=decimal_units(b.value,100000000);
    if (x!=y) return x>y;
    auto ac=cost_rank(a.cost),bc=cost_rank(b.cost);
    return ac==bc ? ai<bi : ac<bc;
}

// Estimated seconds from the game's animation waits and the recorded
// action intervals. Keep the old reserve cost when carrying inventory.
inline double player_cost(int a,bool clear) {
    if (!clear) return 0.;
    if (a<OWN) return 6.;
    constexpr double seconds[]={5.7,6.,8.3,5.4,6.4,4.6,4.9,3.6,5.4};
    return a>=TAKE ? 6.1+seconds[a-TAKE] : seconds[a-OWN];
}
inline double dealer_cost(int mine,int theirs,int hp,int other,bool ended,bool clear) {
    if (!clear) return 0.;
    // One folded response can include multiple visible item animations.
    return 5.*(mine+theirs)+(ended ? 6. : 0.)+2.*(hp>0 || other>0);
}
template<class S> struct Choices {
    S rows[MAX_ACTIONS];
    int action[MAX_ACTIONS], order[MAX_ACTIONS], size=0;
    double top=-1e100;
    void offer(const S &row,int a,int i) {
        rows[size]=row; action[size]=a; order[size]=i; ++size;
        top=std::max(top,row.value);
    }
    int pick(bool clear) const {
        require(size>0);
        int j=0;
        for(int i=1;i<size;++i)
            if(prefer(rows[i],order[i],rows[j],order[j],top,clear)) j=i;
        return j;
    }
};
} // namespace policy
} // namespace bs
