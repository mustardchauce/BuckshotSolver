#pragma once
#include "rules.hpp"
#include <memory>
#include <atomic>

namespace bs {
// Compact append-only storage with stable references through nested expansions.
// All blocks are reclaimed as a unit at the end of a request.
template<class T> struct Pool {
    static constexpr unsigned SHIFT=11;
    std::vector<std::unique_ptr<T[]>> pages;
    Id size=0;
    T &operator[](Id i) {return pages[i>>SHIFT][i&((1u<<SHIFT)-1)];}
    Id push(const T &t) {
        if (!(size&((1u<<SHIFT)-1))) pages.emplace_back(new T[1<<SHIFT]);
        (*this)[size]=t;
        return size++;
    }
};

struct Info {
    World w;
    U64 hash;
    Id multi=NONE, head=NONE;
    int excluded=-1;
    Id cached=NONE;
    double hint=std::numeric_limits<double>::quiet_NaN();
};
struct Edge {double p; Id child;};
struct Range {Id first, end, next; int action;};
// As in Python 3.12 sum(). Do not rely on the process-wide x87 precision,
// which can be only 53 bits in a Windows host even for long double.
struct Sum {
    double hi=0., lo=0.;
    Sum(double x=0.) : hi(x) {}
    void operator+=(double x) {
        double t=hi+x;
        lo+=std::abs(hi)>=std::abs(x) ? (hi-t)+x : (x-t)+hi;
        hi=t;
    }
    operator double() const {return hi+lo;}
};
struct Bucket {
    World w;
    int label;
    Sum p;
    std::vector<Member> rows;
};
// CPython rounds a binary64 input to a decimal grid. Multiplying by a
// power of ten in binary can manufacture a half tie (0.19999999999995 is
// just below one). Resolve that uncommon case using the exact product.
inline long long decimal_units(double x, U64 scale) {
    double v=std::abs(x)*double(scale);
    U64 integer=U64(v);
    double rem=v-double(integer);
    if (rem==.5) {
        int e=0;
        U64 mantissa=U64(std::ldexp(std::frexp(std::abs(x),&e),53));
        using Wide=unsigned __int128;
        Wide product=Wide(mantissa)*scale;
        Wide midpoint=(Wide(2)*integer+1)<<(52-e);
        integer+=product>midpoint || (product==midpoint && (integer&1));
    } else if (rem>.5) ++integer;
    return x<0 ? -static_cast<long long>(integer) : static_cast<long long>(integer);
}
inline double round13(double x) {
    return double(decimal_units(x,10000000000000ULL))/10000000000000.;
}
// Match search.py. One bit of noise in the expected cost of two tied
// continuations must not select a different resource ledger. Quantize
// only the comparison, never the cost accumulated in a parent.
inline long long cost_rank(double cost) {
    return decimal_units(cost,10000000000ULL);
}

class Graph : public Rules {
    std::vector<Id> slots;
    std::deque<std::vector<Member>> multis;
    std::unordered_multimap<U64,Id> distributions;
    // In a factored search the public component of each member is
    // identical, including the (inactive) ledger. Store private fields
    // in a flat arena, with one range per distinct posterior. The high
    // bit distinguishes these ranges from general-purpose distributions.
    static constexpr Id COMPACT=1u<<31;
    struct Part {double p; Id support,bits;};
    struct Interval {Id start,count;};
    Pool<Part> packed;
    std::vector<Interval> intervals;
    size_t members=0;
    void count_members(size_t n) {
        members+=n;
        if (members>std::max<size_t>(1600000,size_t(cfg.max_groups)*2))
            throw Abort{MEMORY_LIMIT};
    }
    bool equal_parts(Id id,const std::vector<Member> &rows) {
        if (id==NONE || !(id&COMPACT)) return false;
        auto span=intervals[id&~COMPACT];
        if (span.count!=rows.size()) return false;
        for (Id i=0;i<span.count;++i) {
            const auto &a=packed[span.start+i];
            const auto &b=rows[i];
            if (a.p!=b.p || a.support!=b.w.support || a.bits!=b.w.private_bits()) return false;
        }
        return true;
    }
    Id save_parts(const std::vector<Member> &rows) {
        count_members(rows.size());
        Id id=COMPACT|Id(intervals.size());
        intervals.push_back({packed.size,Id(rows.size())});
        for (auto &m:rows) packed.push({m.p,m.w.support,m.w.private_bits()});
        return id;
    }
    unsigned tick=0;
    Id position(U64 hash) const {return Id(hash)&Id(slots.size()-1);}
    void grow() {
        slots.assign(slots.size()*2,NONE);
        for (Id i=0;i<groups.size;++i) {
            Id k=position(groups[i].hash);
            while (slots[k]!=NONE) k=position(k+1);
            slots[k]=i;
        }
    }
    Id intern(const World &w,U64 hash,Id multi=NONE,
              const std::vector<Member> *parts=nullptr) {
        Id k=position(hash);
        while (slots[k]!=NONE) {
            auto &e=groups[slots[k]];
            if (e.hash==hash && e.w==w &&
                (parts ? equal_parts(e.multi,*parts) : e.multi==multi))
                return slots[k];
            k=position(k+1);
        }
        if (groups.size>=Id(cfg.max_groups)) throw Abort{MEMORY_LIMIT};
        Info g{w,hash};
        g.multi=parts?save_parts(*parts):multi;
        Id id=groups.push(g); slots[k]=id;
        if (groups.size*10>=slots.size()*7) grow();
        return id;
    }
    Id one_world(const World &w) { return intern(w,w.hash()); }
    // Health, turn, inventories and public counters often vary independently
    // of the private distribution. Store the latter only once. Quota offsets
    // are XOR-relative to the first world so a genuinely different ledger
    // inside a group remains representable. Hash hits are checked in full.
    Id distribution(std::vector<Member> &rows,U64 hash) {
        auto range=distributions.equal_range(hash);
        for (auto i=range.first;i!=range.second;++i)
            if (multis[i->second]==rows) return i->second;
        count_members(rows.size());
        Id id=Id(multis.size());
        if (rows.capacity()>2*rows.size()) rows.shrink_to_fit();
        multis.emplace_back(std::move(rows));
        distributions.emplace(hash,id);
        return id;
    }
    // Same order as search.world_order for the uniform mode. In particular the
    // support ID is an insertion index, not a portable sort key.
    bool before(const World &a,const World &b) const {
        if (a.support!=b.support) {
            const auto &x=support[a.support].key.bits;
            const auto &y=support[b.support].key.bits;
            for (int i=0;i<4;++i) if (x[i]!=y[i]) {
                const U64 bit=U64(1)<<__builtin_ctzll(x[i]^y[i]);
                bool left=x[i]&bit;
                const auto &other=left?y:x;
                bool more=(other[i]&~(bit|(bit-1)))!=0;
                for (int j=i+1;j<4;++j) more|=other[j]!=0;
                return left==more;
            }
        }
        unsigned x=a.known_mask, y=b.known_mask;
        while (x && y) {
            int i=__builtin_ctz(x), j=__builtin_ctz(y);
            if (i!=j) return i<j;
            if ((a.live_mask^b.live_mask)&(1<<i)) return !(a.live_mask&(1<<i));
            x &= x-1; y &= y-1;
        }
        if (x || y) return !x;
        if (a.known!=b.known) return a.known<b.known;
        if (a.target!=b.target) return (a.target?3-a.target:0)<(b.target?3-b.target:0);
        if (a.has(USED_MED)!=b.has(USED_MED)) return !a.has(USED_MED);
        if (a.has(USED_SAW)!=b.has(USED_SAW)) return !a.has(USED_SAW);
        if (a.cigs!=b.cigs) return a.cigs<b.cigs;
        return a<b;
    }
    Id canonical(std::vector<Member> &rows,bool normalized=false,bool compact=false) {
        if (!normalized) {
            rows.erase(std::remove_if(rows.begin(),rows.end(),
                                      [](const Member &m){return m.p<=1e-14;}),rows.end());
        }
        require(!rows.empty());
        if (rows.size()<=20) {
            for (size_t i=1;i<rows.size();++i) {
                if (!before(rows[i].w,rows[i-1].w)) continue;
                Member r=rows[i];
                size_t j=i;
                do {rows[j]=rows[j-1]; --j;} while (j && before(r.w,rows[j-1].w));
                rows[j]=r;
            }
        } else {
            std::stable_sort(rows.begin(),rows.end(),[this](const Member &a,const Member &b){
                return before(a.w,b.w);
            });
        }
        size_t n=0;
        for (auto &m:rows) {
            if (n && m.w==rows[n-1].w) rows[n-1].p+=m.p;
            else rows[n++]=m;
        }
        rows.resize(n);
        if (n==1) return one_world(rows[0].w);
        // Match search.canonical. Independent decimal rounding can
        // create or lose probability on every transition. Scale the
        // rounded weights together before interning the distribution.
        if (!normalized) {
            Sum total_p, mass;
            for (auto &m:rows) total_p+=m.p;
            for (auto &m:rows) {
                m.p=round13(m.p/double(total_p));
                mass+=m.p;
            }
            rows.erase(std::remove_if(rows.begin(),rows.end(),
                                      [](const Member &m){return m.p==0.;}),rows.end());
            require(!rows.empty() && double(mass)>0.);
            if (rows.size()==1) return one_world(rows[0].w);
            if (double(mass)!=1.) for (auto &m:rows) m.p/=double(mass);
        }
        World common=rows[0].w;
        U64 hash=0;
        for (auto &m:rows) {
            require(common.same_visible(m.w));
            m.w.hp=m.w.dhp=0;
            m.w.flags&=~1023;
            m.w.mine=m.w.theirs=0;
            m.w.my_delta^=common.my_delta;
            m.w.dealer_delta^=common.dealer_delta;
            U64 raw;
            std::memcpy(&raw,&m.p,8);
            if (compact) {
                require(!m.w.my_delta && !m.w.dealer_delta);
                hash=mix(hash ^ (U64(m.w.support)<<32) ^ m.w.private_bits() ^ raw);
            } else hash=mix(hash ^ m.w.hash() ^ raw);
        }
        if (compact) return intern(common,mix(common.hash()^hash),NONE,&rows);
        Id multi=distribution(rows,hash);
        return intern(common,mix(common.hash()^hash),multi);
    }

    // Merge matching dealer endpoints at every recursion level, in first
    // occurrence order, before multiplying by the parent's weight. Deferring
    // the merge can change a decimal tie and fragment the transposition table.
    struct Endpoint { World w; double p; int left; };
    struct Fold {
        std::vector<Endpoint> rows;
        std::unordered_multimap<U64,Id> index;
        static constexpr Id linear=16;
        void add(const World &w,double p,int left) {
            if (p<=1e-15) return;
            if (rows.size()<linear) {
                for (auto &e:rows) if (e.left==left && e.w==w) {e.p+=p;return;}
            } else {
                if (rows.size()==linear && index.empty())
                    for (Id i=0;i<linear;++i) index.emplace(rows[i].w.hash(),i);
                auto range=index.equal_range(w.hash());
                for (auto i=range.first;i!=range.second;++i) {
                    auto &e=rows[i->second];
                    if (e.left==left && e.w==w) {e.p+=p;return;}
                }
                if (rows.size()>=100000) throw Abort{MEMORY_LIMIT};
                index.emplace(w.hash(),Id(rows.size()));
            }
            rows.push_back({w,p,left});
        }
    };
    std::array<Fold,31> folds;
    const std::vector<Endpoint> &fold(const World &w,int left) {
        auto &out=folds[left];
        out.rows.clear(); out.index.clear();
        check_clock();
        dealer(w,[&](const World &next,double p,int) {
            if (p<=1e-15) return;
            if (left==1 || next.has(TURN) || next.done()) out.add(next,p,left-1);
            else for (auto &child:fold(next,left-1))
                out.add(child.w,p*child.p,child.left);
        });
        if (out.rows.empty()) out.add(w,1.,left);
        return out.rows;
    }
protected:
    Pool<Info> groups;
    Pool<Edge> edges;
    Pool<Range> ranges;
    Stats stats{};
    Id root=NONE;
    Clock::time_point deadline;
    Cancel cancel;
    const std::atomic<int> *shared_stop=nullptr;
    BoundaryFn boundary;
    explicit Graph(const Config &c, const Input *inputs, int n, Cancel cb, BoundaryFn fn)
            : Rules(c), slots(512,NONE), cancel(cb), boundary(fn) {
        require(n>=1 && n<=32768 && c.max_hp>=1 && c.max_hp<=8 &&
                c.dealer_max_hp>=1 && c.dealer_max_hp<=8 && c.fold>=0 && c.fold<=30 &&
                c.memo_limit>=1 && c.memo_limit<=120000 && c.node_limit>0 &&
                c.max_groups>0 && c.max_groups<=4000000 && c.mean>0);
        std::vector<Member> rows; rows.reserve(n);
        for (int i=0;i<n;++i) {
            auto w=unpack(inputs[i]);
            require(w.has(TURN) && std::isfinite(inputs[i].weight) && inputs[i].weight>0);
            if (i) require(w.same_visible(rows[0].w) && inputs[i].n==inputs[0].n);
            rows.push_back({w,inputs[i].weight});
        }
        root=canonical(rows,true);
    }
    void check_clock(bool force=false) {
        if (force || !(++tick&1023)) {
            if (Clock::now()>=deadline) throw Abort{TIME_LIMIT};
            if (shared_stop) {
                int status=shared_stop->load(std::memory_order_relaxed);
                if (status) throw Abort{status};
            }
            if (cancel) {
                int status=cancel();
                if (status) throw Abort{status==MEMORY_LIMIT?MEMORY_LIMIT:CANCELLED};
            }
        }
    }
    void start_budget(double seconds) {
        deadline=Clock::now()+std::chrono::duration_cast<Clock::duration>(
                  std::chrono::duration<double>(std::min(3600.,std::max(0.,seconds))));
        check_clock(true);
    }
    template<class F> void members_of(const World &base,Id multi,F visit) {
        if (multi==NONE) visit(base,1.);
        else if (multi&COMPACT) {
            auto span=intervals[multi&~COMPACT];
            for (Id i=0;i<span.count;++i) {
                const auto &row=packed[span.start+i];
                World w=base;
                w.support=row.support;
                w.set_private(row.bits);
                visit(w,row.p);
            }
        } else for (auto &row:multis[multi]) {
            World w=row.w;
            w.hp=base.hp; w.dhp=base.dhp;
            w.flags|=base.flags&1023;
            w.mine=base.mine; w.theirs=base.theirs;
            w.my_delta^=base.my_delta;
            w.dealer_delta^=base.dealer_delta;
            visit(w,row.p);
        }
    }
    template<class F> void each(Id id,F visit) {
        members_of(groups[id].w,groups[id].multi,visit);
    }
    U64 distribution_count() const {return multis.size()+intervals.size();}
    // The parallel worker owns compact local references. Its shared
    // copies are charged once in the request's own identity table.
    size_t local_bytes() const {
        return 128*(members-packed.size)+128*multis.size()+
            (packed.pages.size()<<Pool<Part>::SHIFT)*sizeof(Part)+
            intervals.capacity()*sizeof(Interval)+slots.capacity()*sizeof(Id)+
            (groups.pages.size()<<Pool<Info>::SHIFT)*sizeof(Info)+support.bytes();
    }
    U64 member_count() const {return members;}
    // Both search schedules share the same public observation partition.
    // The caller decides whether to store the entire edge or just its result.
    std::vector<Bucket> scratch_buckets;
    template<class F> void observations(const World &base,Id multi,int action,F accept) {
        // For a single state every player's observation is unique, except
        // the two raw phone indices that both identify position six.
        if (action && multi==NONE && action!=OWN+PHONE && action!=TAKE+PHONE) {
            player(base,action,[&](const World &w,double p,int label){
                ++stats.worlds;
                Bucket bucket{w,label,p,{}};
                accept(bucket);
            });
        } else {
            // A transition is finished before the search descends.
            // Keep storage across expansions, including the small row vectors.
            auto &b=scratch_buckets;
            size_t used=0,emitted=0;
            members_of(base,multi,[&](const World &w,double weight){
                check_clock();
                auto emit=[&](World t,double probability,int label) {
                    if (++emitted>1500000) throw Abort{MEMORY_LIMIT};
                    ++stats.worlds;
                    double p=probability*weight;
                    if (!t.dhp) {t.set(WIN); t.set(TURN,false);}
                    for (size_t i=0;i<used;++i) {
                        auto &bucket=b[i];
                        if (label!=bucket.label || !bucket.w.same_visible(t) ||
                            support[t.support].key.n!=support[bucket.w.support].key.n) continue;
                        if (bucket.rows.empty()) {
                            if (bucket.w==t) {bucket.p+=p; return;}
                            bucket.rows.push_back({bucket.w,bucket.p});
                        }
                        bucket.rows.push_back({t,p});
                        bucket.p+=p;
                        return;
                    }
                    if (used==b.size()) b.push_back({t,label,p,{}});
                    else {
                        auto &q=b[used]; q.label=label; q.w=t;
                        q.p=p; q.rows.clear();
                    }
                    ++used;
                };
                if (action) player(w,action,emit);
                else if (cfg.fold && support[w.support].key.n<=cfg.fold_shells &&
                        total(w.theirs)<=cfg.fold_items) {
                    ++stats.folds;
                    for (auto &e:fold(w,cfg.fold))
                        emit(e.w,e.p,256+(w.hp-e.w.hp)*64+(cfg.fold-e.left));
                } else dealer(w,emit);
            });
            for (size_t i=0;i<used;++i) accept(b[i]);
        }
    }
    static void strip_public(World &w) {
        w.hp=w.dhp=0; w.mine=w.theirs=0; w.flags&=~1023;
    }
    Id private_id(Bucket &b,bool normalized=false) {
        if (b.rows.empty()) {
            auto w=b.w; strip_public(w);
            return one_world(w);
        }
        for (auto &r:b.rows) strip_public(r.w);
        return canonical(b.rows,normalized,true);
    }
    Range branch(Id id,int action) {
        Info &g=groups[id];
        for (Id r=g.head;r!=NONE;r=ranges[r].next)
            if (ranges[r].action==action) {++stats.branches; return ranges[r];}
        check_clock();
        Range range{edges.size,0,g.head,action};
        if (edges.size>=Id(cfg.max_groups)*4 || ranges.size>=Id(cfg.max_groups)*3)
            throw Abort{MEMORY_LIMIT};
        observations(g.w,g.multi,action,[&](Bucket &bucket){
            Id child=bucket.rows.empty() ? one_world(bucket.w) : canonical(bucket.rows);
            edges.push({bucket.p,child});
        });
        range.end=edges.size;
        require(range.end>range.first);
        g.head=ranges.push(range);
        return range;
    }

    // An own item is inert only if every observation yields precisely the
    // information set obtained by removing the item, including private memory.
    bool inert(Id id,int item) {
        Info &g=groups[id];
        if (item==CIG && g.w.hp<cfg.max_hp) return false;
        if (item!=CIG && item!=GLASS && item!=PHONE) return false;
        if (item==GLASS) {
            const auto &s=support[g.w.support];
            if (s.current_live && s.current_live!=s.size) return false;
        }
        if (g.multi==NONE) {
            if (g.w.target || g.w.known!=-1) return false;
            if (item!=PHONE) return true;
            const auto &s=support[g.w.support];
            if (s.size==1) return true;
            for (int pos=1;pos<std::min(7,s.key.n);++pos) {
                Id f=support.filter(g.w.support,pos,1);
                if (f && f!=g.w.support) return false;
            }
            return true;
        }
        std::vector<Member> spent;
        each(id,[&](World w,double p) {w.mine-=one(item); spent.push_back({w,p});});
        Id expected=canonical(spent);
        auto range=branch(id,OWN+item);
        for (Id j=range.first;j!=range.end;++j) if (edges[j].child!=expected) return false;
        return true;
    }
    int excluded(Id id) {
        if (!cfg.filter_inert) return 0;
        auto &g=groups[id];
        if (g.excluded==-1) {
            int mask=0;
            for (int i : {CIG,GLASS,PHONE})
                if (count(g.w.mine,i) && inert(id,i)) mask |= (1<<(OWN+i));
            g.excluded=mask;
        }
        return g.excluded;
    }
};
} // namespace bs
