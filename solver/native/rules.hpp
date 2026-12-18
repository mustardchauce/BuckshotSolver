#pragma once
#include "types.hpp"

namespace bs {
// These transitions implement the public, uniform-scan rules of planning.py and
// opponent_combo.py. Different private outcomes with one public label must stay
// in the same information set. Ordered hypotheses use the Python backend.
class Rules {
protected:
    Config cfg;
    Supports support;
    explicit Rules(const Config &c) : cfg(c) {}

    World unpack(const Input &x) {
        require(x.hp>0 && x.hp<=cfg.max_hp && x.dhp>0 && x.dhp<=cfg.dealer_max_hp);
        require(x.n>=1 && x.n<=8 && x.count>0 && x.count<=256);
        require(x.flags>=0 && x.flags<4096 && !(x.flags & (WIN|DEAD|RELOAD)));
        require(x.known>=-1 && x.known<=1 && x.target>=0 && x.target<=2 &&
                x.cigs>=-1 && x.cigs<=16 && x.known_mask>=0 && x.known_mask<256 &&
                (x.live_mask & ~x.known_mask)==0);
        World w;
        w.hp=x.hp; w.dhp=x.dhp; w.flags=x.flags;
        w.known_mask=x.known_mask; w.live_mask=x.live_mask;
        w.known=x.known; w.target=x.target; w.cigs=x.cigs;
        for (int i=0;i<SLOTS;++i) {
            require(x.mine[i]>=0 && x.mine[i]<=8 && x.theirs[i]>=0 && x.theirs[i]<=8);
            require(x.my_delta[i]>=-48 && x.my_delta[i]<=48 &&
                    x.dealer_delta[i]>=-48 && x.dealer_delta[i]<=48);
            w.mine |= one(i)*x.mine[i]; w.theirs |= one(i)*x.theirs[i];
            w.my_delta |= quota_unit(i)*(64+x.my_delta[i]);
            w.dealer_delta |= quota_unit(i)*(64+x.dealer_delta[i]);
        }
        require(total(w.mine)<=8 && total(w.theirs)<=8);
        SupportKey key; key.n=x.n;
        for (int i=0;i<x.count;++i) {
            require(x.sequences[i]>=0 && x.sequences[i]<(1<<x.n));
            key.add(x.sequences[i]);
        }
        w.support=support.add(key);
        require(support[w.support].size==x.count);
        return w;
    }

    template<class W> static void begin_turn(W &w) {
        bool skip=w.has(CUFF_P);
        w.set(CUFF_P,false); w.set(REC_P,skip); w.set(TURN,!skip);
    }
    template<class W> static void pass_turn(W &w) {
        w.set(TURN,false);
        w.set(REC_D,w.has(CUFF_D));
        if (w.has(CUFF_D)) {
            w.set(CUFF_D,false);
            begin_turn(w);
        }
    }
    template<class F> void current(const World &w, F visit) {
        const auto &s=support[w.support];
        for (int v : {1,0}) {
            Id f=support.filter(w.support,0,v);
            if (f) visit(double(support[f].size)/s.size, v, f);
        }
    }
    // Public counters depend on the observed outcome, never on which
    // private hypothesis produced it. Keep this shared with exact search.
    template<class W> void player_counters(W &t,int a,int label,bool empty) const {
        if (a==SELF || a==OTHER) {
            int dmg=t.has(SAW_P)?2:1;
            t.set(SAW_P,false);
            if (label && a==SELF && t.hp<=dmg) {
                t.hp=0; t.set(DEAD); t.set(TURN,false);
            } else if (label && a==OTHER && t.dhp<=dmg) {
                t.dhp=0; t.set(WIN); t.set(TURN,false);
            } else {
                if (label && a==SELF) t.hp-=dmg;
                if (label && a==OTHER) t.dhp-=dmg;
                if (a==SELF && !label) begin_turn(t); else pass_turn(t);
                if (empty) t.reload();
            }
            return;
        }
        switch (a-(a>=TAKE?TAKE:OWN)) {
        case CIG: t.hp=std::min(cfg.max_hp,t.hp+1); break;
        case SAW: t.set(SAW_P); break;
        case CUFF: t.set(CUFF_D); break;
        case BEER: if (empty) t.reload(); break;
        case MED:
            if (label) t.hp=std::min(cfg.max_hp,t.hp+2);
            else if (!--t.hp) { t.set(DEAD); t.set(TURN,false); }
            break;
        }
    }
    template<class F> void player(World w, int a, F emit) {
        w.known=-1; w.target=0;
        if (a==SELF || a==OTHER) {
            current(w,[&](double p,int v,Id){
                World t=w; t.support=support.pop(w.support,v); t.shift();
                player_counters(t,a,v,!t.support);
                emit(t,p,v);
            });
            return;
        }
        const bool stolen=a>=TAKE;
        const int item=a-(stolen?TAKE:OWN);
        if (stolen) {
            w.mine-=one(AD); w.theirs-=one(item);
            if (cfg.quota) w.my_delta-=quota_unit(item);
            if (item==CIG) w.cigs=std::max(0,int(w.cigs)-1);
        } else {
            w.mine-=one(item);
        }
        switch (item) {
        case CIG: case SAW: case CUFF: player_counters(w,a,0,false); break;
        case GLASS:
            current(w,[&](double p,int v,Id f){World t=w; t.support=f; emit(t,p,v);});
            return;
        case INV:
            w.support=support.flip(w.support);
            if (w.known_mask&1) w.live_mask^=1;
            break;
        case BEER:
            current(w,[&](double p,int v,Id){
                World t=w; t.support=support.pop(w.support,v); t.shift();
                player_counters(t,a,v,!t.support);
                emit(t,p,v);
            });
            return;
        case PHONE: {
            const auto &s=support[w.support];
            if (s.key.n<=1) break;
            for (int raw=1;raw<s.key.n;++raw) {
                int pos=raw==7 ? 6 : raw;
                for (int v : {1,0}) {
                    Id f=support.filter(w.support,pos,v);
                    if (!f) continue;
                    World t=w; t.support=f;
                    emit(t, (1./(s.key.n-1))*(double(support[f].size)/s.size), 2*pos+v);
                }
            }
            return;
        }
        case MED: {
            World good=w; player_counters(good,a,1,false);
            emit(good,.5,1);
            player_counters(w,a,0,false);
            emit(w,.5,0);
            return;
        }
        case AD: break;  // steal window timed out
        }
        emit(w,1.,0);
    }
    void prepare(World &w) {
        if (w.known!=-1) return;
        const auto &s=support[w.support];
        const int mask=w.known_mask & ((1<<s.key.n)-1);
        const int live=bitcount(mask & w.live_mask);
        const int blank=bitcount(mask)-live;
        if (mask&1) w.known=w.live_mask&1;
        else if (s.first_live==live) w.known=0;
        else if (s.key.n-s.first_live==blank) w.known=1;
        else if (s.key.n==1) w.known=s.first_live;
        if (w.known!=-1) w.target=w.known?OTHER:SELF;
    }
    bool actionable(const World &w, int i, int n) const {
        switch (i) {
        case GLASS:return w.known<0 && n!=1;
        case CIG:return w.dhp<cfg.dealer_max_hp;
        case MED:return w.dhp>1 && w.dhp<cfg.dealer_max_hp && !w.has(USED_MED) &&
                        !(w.cigs<0?count(w.theirs,CIG):w.cigs);
        case BEER:return w.known!=1 && n!=1;
        case CUFF:return !w.has(CUFF_P|REC_P) && n!=1;
        case SAW:return !w.has(SAW_D) && w.known==1;
        case PHONE:return n>2;
        case INV:return w.known==0;
        default:return false;
        }
    }

    template<class F> void dealer_item(World w,int i,bool stolen,double pa,F &emit) {
        // Only beer reveals its result to the player. The other label contains
        // the item and its source but never a privately observed position.
        const int label=16+2*i+(stolen?32:0);
        w.cigs=w.scanned()-(i==CIG);
        if (stolen) {
            w.theirs-=one(AD); w.mine-=one(i);
            if (cfg.quota) {
                w.dealer_delta+=quota_unit(AD);
                w.dealer_delta-=quota_unit(i);
                if (i!=SAW) w.my_delta+=quota_unit(i);
            }
        } else w.theirs-=one(i);
        switch (i) {
        case CIG: w.dhp=std::min(cfg.dealer_max_hp,w.dhp+1); break;
        case CUFF: w.set(CUFF_P); break;
        case SAW: w.set(SAW_D|USED_SAW); w.target=OTHER; break;
        case GLASS:
            current(w,[&](double p,int v,Id f){
                World t=w; t.support=f; t.known=v; t.target=v?OTHER:SELF; t.learn(0,v);
                emit(t,pa*p,label);
            });
            return;
        case INV:
            w.support=support.flip(w.support);
            w.known=1; w.target=OTHER; w.learn(0,1);
            break;
        case BEER:
            current(w,[&](double p,int v,Id){
                World t=w; t.support=support.pop(w.support,v);
                // _use_item_uncached clears transient knowledge but preserves target.
                t.shift();
                if (!t.support) t.reload();
                emit(t,pa*p,label+v);
            });
            return;
        case PHONE: {
            const auto &s=support[w.support];
            for (int pos=1;pos<s.key.n;++pos) for (int v : {1,0}) {
                Id f=support.filter(w.support,pos,v);
                if (!f) continue;
                World t=w; t.support=f; t.learn(pos,v);
                emit(t,pa*(1./(s.key.n-1)*support[f].size/s.size),label);
            }
            return;
        }
        case MED: {
            World good=w; good.dhp=std::min(cfg.dealer_max_hp,w.dhp+2);
            good.set(USED_MED); emit(good,pa*.5,label);
            --w.dhp; w.set(USED_MED); emit(w,pa*.5,label);
            return;
        }
        }
        emit(w,pa,label);
    }

    template<class F> void dealer_end(const World &w,int target,double pa,F &emit) {
        current(w,[&](double p,int v,Id){
            World t=w; t.support=support.pop(w.support,v);
            int dmg=w.has(SAW_D)?2:1;
            t.set(SAW_D|USED_MED|USED_SAW,false);
            if (v && target==OTHER) t.hp=std::max(0,int(w.hp)-dmg);
            if (v && target==SELF) t.dhp=std::max(0,int(w.dhp)-dmg);
            t.cigs=w.scanned(); t.shift(); t.target=0;
            if (!t.hp) { t.set(DEAD); t.set(TURN,false); }
            else if (!t.dhp) { t.set(WIN); t.set(TURN,false); }
            else if (!t.support) t.reload();
            else if (target==SELF && !v) t.set(TURN,false);
            else begin_turn(t);
            emit(t,pa*p,2*target+v);
        });
    }
    // For a complete dealer observation, record every inventory count
    // inspected on any branch, including negative availability tests.
    U64 observed=0;
    template<class F> void dealer(World w,F emit) {
        prepare(w);
        const auto &s=support[w.support];
        int n=s.key.n;
        bool ad=count(w.theirs,AD);
        if (ad) observed|=15*one(CIG); // scanned()
        for (int side=0;side<=int(ad);++side) {
            U64 bag=side?w.mine:w.theirs;
            int sum=0, valid=0;
            for (int i=1;i<SLOTS;++i) if ((side || count(bag,i)) && actionable(w,i,n)) {
                if (side) observed|=15*one(i);
                if (!count(bag,i)) continue;
                sum+=count(bag,i); valid |= 1<<i;
            }
            if (!sum) continue;
            for (int i=1;i<SLOTS;++i) if (valid & (1<<i))
                dealer_item(w,i,side!=0,double(count(bag,i))/sum,emit);
            return;
        }
        bool saw=count(w.theirs,SAW);
        if (!saw && ad && !w.has(USED_SAW|SAW_D) && w.known!=0) observed|=15*one(SAW);
        double p=2*s.first_live>n?1.:2*s.first_live<n?0.:.5;
        if (!w.has(USED_SAW|SAW_D) && w.known!=0 && (saw || (ad&&count(w.mine,SAW)))) {
            if (p>0) dealer_item(w,SAW,!saw,p,emit);
            if (p<1) dealer_end(w,SELF,1.-p,emit);
        } else if (w.target) {
            dealer_end(w,w.target,1.,emit);
        } else {
            if (p>0) dealer_end(w,OTHER,p,emit);
            if (p<1) dealer_end(w,SELF,1.-p,emit);
        }
    }
};
} // namespace bs

