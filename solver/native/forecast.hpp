#pragma once
#include "graph.hpp"

namespace bs {
// The overlay uses mode 3. Offline modes 1 and 2 also have access to
// observed quota offsets and the load profile. See continuation.py.
// Construct one public row per information set. Do not score hidden sequences
// independently and take a separate decision on each one.
struct Features {
    double x[FEATURES]{};
    int i=0;
    void put(double a) {x[i++]=a;}
    void fraction(double a) {put(double(decimal_units(a,100000000ULL))/100000000.);}
    double logit(const Fit &fit) const {
        double z=fit.bias;
        if (!fit.trees) {
            for (int k=0;k<FEATURES;++k) z+=x[k]*fit.weights[k];
        } else {
            for (int j=0;j<fit.trees;++j) {
                int k=fit.roots[j];
                for (;;) {
                    const auto &node=fit.nodes[k];
                    if (node.feature<0) {z+=node.value;break;}
                    k=x[node.feature]<=node.value ? node.left : node.right;
                }
            }
        }
        return z;
    }
    void bag(U64 bits,int load,int repeat) {
        for (int k=0;k<SLOTS;++k) put(count(bits,k));
        int n=total(bits);
        put(n);
        if (load==5) put(std::min(8-n,repeat));
        else {
            int sum=0;
            for (int d=2;d<=5;++d) sum+=std::min(8-n,d);
            put(sum*.25);
        }
    }
    void quota(U64 bits) {
        for (int k=0;k<SLOTS;++k) put(int((bits>>(7*k))&127)-64);
    }
};

class Estimator : public Graph {
protected:
    using Graph::Graph;
    Features features(const World &w,Id id) {
        bool carry=w.has(WIN), reload=w.has(RELOAD) && !carry;
        bool open=!(carry||reload);
        require(!open || id!=NONE);
        int hp=carry?0:w.hp, dhp=carry?0:w.dhp, maximum=carry?0:cfg.max_hp;
        int load=carry?1:cfg.load, draw=carry?0:cfg.repeat_draw;
        int n=open?support[w.support].key.n:0;
        bool dealer=open && !w.has(TURN);
        bool saw=!carry && w.has(SAW_P|SAW_D);
        Features a;
        a.put(carry);a.put(reload);a.put(cfg.stage==3 && !carry);
        a.put(load);a.put(carry?0:cfg.repeat_n);a.put(draw);
        a.put(hp);a.put(dhp);a.put(maximum);a.put(saw);a.put(dealer);
        for (int flag:{CUFF_P,CUFF_D,REC_P,REC_D}) a.put(open && w.has(flag));
        a.put(n);
        double probs[8]{},knows=0.,known_count=0.,target=0.;
        if (open) each(id,[&](const World &m,double weight) {
            const auto &seq=support[m.support];
            for (int j=0;j<n;++j) probs[j]+=weight*seq.live_at[j]/seq.size;
            unsigned mask=m.known_mask|(m.known!=-1);
            if (mask&1) knows+=weight;
            known_count+=weight*bitcount(mask);
            if (m.target) target+=weight;
        });
        int certain=0;
        double live=0.;
        for (int j=0;j<n;++j) {
            live+=probs[j];
            certain+=probs[j]<=1.e-9 || probs[j]>=1.-1.e-9;
        }
        a.fraction(live);a.fraction(probs[0]);a.fraction(probs[1]);a.put(certain);
        a.fraction(knows);a.fraction(known_count);a.fraction(target);
        a.put(n && (probs[0]<=1.e-9 || probs[0]>=1.-1.e-9));
        a.fraction(dealer?probs[0]:0.);
        a.fraction(dealer && hp<=1+saw?probs[0]:0.);
        a.fraction(!dealer && dhp<=1+saw?probs[0]:0.);
        a.put(hp-dhp);a.put(maximum-hp);a.put(maximum-dhp);
        a.bag(w.mine,load,draw);a.bag(w.theirs,load,draw);
        a.quota(w.my_delta);a.quota(w.dealer_delta);
        require(a.i==FEATURES);
        return a;
    }
    double forecast(const World &w,Id id) {
        if (w.has(DEAD) || w.hp==0) return -100.;
        if (w.has(WIN) && cfg.clear_win) return 100.;
        const Forecast &fit=*cfg.forecast;
        double z=features(w,id).logit(w.done()?fit.boundary:fit.open);
        if (fit.mode==2) {
            bool carry=w.has(WIN);
            double offset=fit.intercept+fit.carry*carry+fit.stage3*(cfg.stage==3 && !carry);
            double points=(z-offset)/fit.slope;
            return carry?100.+std::clamp(points,-9.,30.):std::clamp(points,-90.,90.);
        }
        return 200./(1.+std::exp(-z))-100.;
    }
};
} // namespace bs
