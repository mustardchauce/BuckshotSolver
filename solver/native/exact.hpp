#pragma once
#include <thread>
#include <numeric>
#include <atomic>
#include <mutex>
#include <type_traits>

namespace bs {
// A full chamber is a finite DAG. Each transition spends at least one
// inventory unit or advances the remaining sequence. There is no depth
// component in this table and no incomplete value can enter it.
//
// The public inventory only decreases. Enumerate its sub-multisets in
// mixed radix: product(count+1) <= 2^8, even with repeated items.
struct Subsets {
    struct Bag {U64 bits=0; int size=0; unsigned available=0;};
    std::array<Bag,256> bag{};
    int step[SLOTS]{};
    int init(U64 root) {
        int n=1;
        for (int k=0;k<SLOTS;++k) {
            step[k]=n;
            int c=count(root,k);
            for (int v=1;v<=c;++v)
                for (int j=0;j<n;++j)
                    bag[v*n+j]={bag[j].bits+v*one(k),bag[j].size+v};
            n*=c+1;
        }
        // Low bits follow legal() for own items. The upper bits
        // encode the distinct order used for the other inventory.
        for (int k=0;k<n;++k) {
            for (int i=0;i<SLOTS;++i)
                if (count(bag[k].bits,player_order[i])) bag[k].available|=1u<<(i+2);
            for (int i=1;i<SLOTS;++i)
                if (count(bag[k].bits,i)) bag[k].available|=1u<<(i+1+SLOTS);
        }
        return n-1;
    }
    int index(U64 bits) const {
        int id=0;
        for (int k=0;k<SLOTS;++k) id+=step[k]*count(bits,k);
        return id;
    }
};

class FullSearch {
    static constexpr Id MAX_NODES=40000000;
    Solver &s;
    Subsets mine,theirs;
    struct Position {
        std::uint8_t mine,theirs,hp,dhp;
        std::uint16_t flags;
        bool has(int f) const {return (flags&f)!=0;}
        void set(int f,bool on=true) {if (on) flags|=f; else flags&=~f;}
        void reload() {set(CUFF_P|CUFF_D|REC_P|REC_D,false); set(TURN|RELOAD);}
        bool done() const {return has(WIN|DEAD|RELOAD);}
        U64 key(Id h) const {
            return mine|(U64(theirs)<<8)|(U64(hp)<<16)|(U64(dhp)<<20)|
                (U64(flags)<<24)|(U64(h)<<32);
        }
    };
    // Bits are positions in the same tie order as legal(). Empty
    // inventory types occupy a gap, so their removal cannot reorder ties.
    static constexpr unsigned blocked(int item) {
        unsigned bits=1u<<(item+1+SLOTS);
        for (int j=0;j<SLOTS;++j)
            if (player_order[j]==item) bits|=1u<<(j+2);
        return bits;
    }
    unsigned available(Position p) const {
        auto own=mine.bag[p.mine];
        constexpr unsigned first=(1u<<(2+SLOTS))-1;
        unsigned bits=3|(own.available&first);
        if (count(own.bits,AD)) bits|=theirs.bag[p.theirs].available&~first;
        if (p.has(SAW_P)) bits&=~blocked(SAW);
        if (p.has(CUFF_D|REC_D)) bits&=~blocked(CUFF);
        return bits;
    }
    static int to_action(int i) {
        if (i<2) return i+1;
        return i<2+SLOTS?OWN+player_order[i-2]:TAKE+(i-1-SLOTS);
    }
    struct Move {double p;Id h;std::uint8_t label;bool empty;};
    struct Span {Id first=0,end=0;};
    struct Private {
        Span move[7]{};
        Id unchanged=NONE,without_scan=NONE,on_turn=NONE,on_skip=NONE;
        int inert=0,checked=0;
        // Cache immutable properties of a local posterior.
        // Index them next to the spans used in the same recursion.
        Id global=NONE;
        signed char n=-1, scan=-1;
    };
    struct Reply {
        double p;
        U64 packed;
        Reply()=default;
        Reply(double probability,Id id,Position child):p(probability),
            packed(child.key(0)|(U64(id)<<36)) {}
        // Shared replies carry a precomputed storage choice. Bit 34
        // sits after the ten public flags and below the posterior id.
        Id id() const {return Id(packed>>36);}
        bool fast() const {return (packed&(U64(1)<<34))!=0;}
        Position state() const {
            return {std::uint8_t(packed),std::uint8_t(packed>>8),
                std::uint8_t((packed>>16)&15),std::uint8_t((packed>>20)&15),
                std::uint16_t((packed>>24)&1023)};
        }
    };
    template<class T> struct Pages {
        Pool<T> storage;
        T &operator[](Id i) { return storage[i]; }
        Id size() const { return storage.size; }
        Id capacity() const { return Id(storage.pages.size())<<Pool<T>::SHIFT; }
        void push_back(const T &t) { storage.push(t); }
    };
    struct Beliefs {
        static constexpr Id SIZE=256;
        std::vector<std::unique_ptr<Private[]>> blocks;
        size_t bytes() const {
            return blocks.size()*(SIZE*sizeof(Private)+64);
        }
    } beliefs;
    Pages<Move> moves;
    // Reuse dealer replies across bags only when every count inspected
    // on every branch is the same. The untouched items carry through.
    struct Test {
        U64 key,access;
        Span span;
        unsigned source() const {return unsigned(access>>56);}
    };
    std::vector<Id> reply_index;
    void grow_replies() {
        Id n=reply_index.empty()?1024:Id(reply_index.size())*2;
        reply_index.assign(n,NONE);
        for (Id i=0;i<tests.size();++i) {
            Id pos=Id(mix(tests[i].key))&(n-1);
            while (reply_index[pos]!=NONE) pos=(pos+1)&(n-1);
            reply_index[pos]=i;
        }
    }
    Pages<Test> tests;
    Pages<Reply> replies;
    std::array<std::vector<Reply>,26> scratch;

    // Comparison never reads outcome mass, only utility and plan cost.
    // Trace every candidate under its selected policy afterwards, retaining
    // all chance branches, and verify both doubles again as we go.
    struct Score {
        double value=0.,cost=0.;
        void add(double probability,const Score &r) {
            value+=probability*r.value;
            cost+=probability*r.cost;
        }
    };
    // Trace is run only after the ranking is fixed. Resource statistics
    // describe the selected policy, never a second reward in the score.
    struct Traced : Result {
        Ledger ledger;
        void add(double p,const Traced &child) {
            Result::add(p,child);
            ledger.add(p,child.ledger);
        }
    };
    Traced finish(Position p,double score,double mass) {
        Traced out;
        out.value=score;
        if (p.has(DEAD)) out.death=mass;
        else {
            int offset=p.has(WIN)?Ledger::WON_MINE:Ledger::RELOAD_MINE;
            if (p.has(WIN)) out.win=mass; else out.reload=mass;
            out.ledger.x[offset]=mine.bag[p.mine].size*mass;
            out.ledger.x[offset+1]=theirs.bag[p.theirs].size*mass;
            out.ledger.x[offset+2]=score;
        }
        return out;
    }
    template<bool Trace> using Rating=std::conditional_t<Trace,Traced,Score>;
    // The public part needs 32 bits and posterior IDs are below 2^22
    // (Graph validates its limit). Each of the two selected actions fits
    // in five bits. A nonzero second action identifies a Joint record.
    struct Row {
        U64 packed;
        double value,cost;
        U64 key() const {return packed&0x003fffffffffffffULL;}
        int best() const {return int(packed>>59);}
        int alternate() const {return int((packed>>54)&31);}
        Score result() const {return {value,cost};}
    };
    static_assert(sizeof(Row)==24 && sizeof(Reply)==16,"Unexpected cache layout");
    struct Joint {Row primary;Score secondary;};
    static_assert(std::is_standard_layout<Joint>::value && sizeof(Joint)==40);
    static Score alternate(const Row *row) {
        require(row->alternate()!=0);
        return reinterpret_cast<const Joint*>(row)->secondary;
    }
    Pool<Row> rows;
    std::vector<Id> slots;
    static constexpr Id EMPTY=0xffffffff, INDEX=0x03ffffff;
    Id mask=0;
    void insert(Id id,U64 hash) {
        Id k=Id(hash)&mask;
        while (slots[k]!=EMPTY) k=(k+1)&mask;
        slots[k]=id|(Id(hash>>32)&~INDEX);
    }
    void resize(Id n) {
        slots.assign(n,EMPTY);
        mask=n-1;
        for (Id id=0;id<rows.size;++id) {
            if (!(id&65535)) s.check_clock(true);
            insert(id,mix(rows[id].key()));
        }
    }
    const Row *find(U64 key,U64 hash) {
        if (pool) return pool->lookup(key,hash);
        Id k=Id(hash)&mask;
        const Id tag=Id(hash>>32)&~INDEX;
        for (;;) {
            Id slot=slots[k];
            if (slot==EMPTY) return nullptr;
            if ((slot&~INDEX)==tag) {
                const Row &r=rows[slot&INDEX];
                if (r.key()==key) return &r;
            }
            k=(k+1)&mask;
        }
    }
    void save(U64 key,U64 hash,const Score &r,int action) {
        if (pool) {publish(key,hash,r,action);return;}
        if (rows.size>=MAX_NODES) throw Abort{MEMORY_LIMIT};
        if (slots.size()<(1u<<26) && (rows.size+1)*10>=slots.size()*7) resize(Id(slots.size())*2);
        Id id=rows.push({key|(U64(action)<<59),r.value,r.cost});
        insert(id,hash);
    }

    // Per-thread posterior IDs and support IDs are local. Translate them
    // into exact shared identities once, comparing every probability,
    // possible sequence and private memory field (not just their hashes).
    struct Part {
        double p;
        Id support, memory;
        bool operator==(const Part &b) const {
            return p==b.p && support==b.support && memory==b.memory;
        }
    };
    struct PartsHash {
        size_t operator()(const std::vector<Part> &parts) const {
            U64 k=0;
            for (const auto &row:parts) {
                U64 x;
                std::memcpy(&x,&row.p,8);
                k=mix(k^x^(U64(row.support)<<32)^row.memory);
            }
            return k;
        }
    };
    struct Shard {
        std::mutex guard;
        std::unordered_map<std::vector<Part>,Id,PartsHash> ids;
    };
    // An endpoint needs no residual private history. Its public value
    // only depends on the two bags and, at reload, the counters and
    // multiplier. Share that small rectangular table across all roots.
    struct Grid {
        using Cell=std::atomic<U64>;
        static constexpr U64 EMPTY_MARK=~U64(0);
        std::unique_ptr<Cell[]> cell;
        Id mine_count=0, pair_count=0, hp_count=0, bytes=0;
        void init(const World &w,const Config &cfg) {
            Id m=1,d=1;
            for (int k=0;k<SLOTS;++k) {
                m*=count(w.mine,k)+1;
                d*=count(w.theirs,k)+1;
            }
            mine_count=m;
            pair_count=m*d;
            hp_count=cfg.max_hp;
            Id n=pair_count*(1+hp_count*cfg.dealer_max_hp*(cfg.forecast?2:1));
            bytes=n*sizeof(Cell);
            cell.reset(new Cell[n]);
            for (Id i=0;i<n;++i) cell[i].store(EMPTY_MARK,std::memory_order_relaxed);
        }
        Cell &at(Position p,bool model) {
            Id slot=0;
            if (!p.has(WIN)) {
                slot=p.hp+hp_count*(p.dhp-1);
                if (model) slot=2*slot-Id(p.has(SAW_P|SAW_D));
            }
            return cell[slot*pair_count+p.theirs*mine_count+p.mine];
        }
    };
    // Blocks have a single writer. A released database index entry
    // publishes both immutable spans along with every referenced
    // posterior and sequence key. A full cache only drops insertions.
    template<class T> struct Slabs {
        static constexpr Id STEP=4096;
        std::atomic<Id> allocated{0};
        std::vector<std::unique_ptr<T[]>> blocks;
        void init(Id count){blocks.resize(count/STEP);}
        T &operator[](Id i){return blocks[i/STEP][i%STEP];}
        Id range(Id &cursor,Id n) {
            if (n>STEP || cursor==NONE) return NONE;
            if (!(cursor%STEP) || cursor%STEP+n>STEP) {
                Id base=allocated.fetch_add(STEP,std::memory_order_relaxed);
                if (base/STEP>=blocks.size()) return cursor=NONE;
                blocks[base/STEP].reset(new T[STEP]);
                cursor=base;
            }
            Id first=cursor;
            cursor+=n;
            return first;
        }
        size_t bytes(){return sizeof(T)*allocated.load(std::memory_order_relaxed);}
    };
    struct ReplyDB {
        static constexpr Id size=1u<<22;
        std::unique_ptr<std::atomic<Id>[]> index;
        std::unique_ptr<const std::vector<Part>*[]> posterior;
        std::unique_ptr<const SupportKey*[]> support;
        Slabs<Test> tests;
        Slabs<Reply> edges;
        void init() {
            index.reset(new std::atomic<Id>[size]);
            for(Id i=0;i<size;++i) index[i].store(NONE,std::memory_order_relaxed);
            posterior.reset(new const std::vector<Part>*[1<<20]);
            support.reset(new const SupportKey*[200000]);
            // Allocate only the page directory here. The old 8M edge
            // limit could fill up on a full, repeated inventory with
            // many distinct observed replies. Each subsequent miss
            // then rebuilt a complete chance subtree. Grow on demand
            // under the existing per-search byte limit. Keep the index
            // at most 3/4 full to bound ordinary probe costs.
            tests.init(size*3/4);
            edges.init(size*6);
        }
        size_t bytes() {
            return index?size*sizeof(Id)+tests.bytes()+edges.bytes()+10000000:0;
        }
        Id find(U64 key,U64 bag,const Subsets &mine) {
            Id k=Id(mix(key))&(size-1);
            for (int j=0;j<64;++j,k=(k+1)&(size-1)) {
                Id slot=index[k].load(std::memory_order_acquire);
                if (slot==NONE) return NONE;
                const auto &r=tests[slot];
                if (r.key==key && !((bag^mine.bag[r.source()].bits)&r.access)) return slot;
            }
            return NONE;
        }
        void publish(Id slot) {
            Id k=Id(mix(tests[slot].key))&(size-1);
            for (int j=0;j<64;++j,k=(k+1)&(size-1)) {
                Id before=NONE;
                if(index[k].load(std::memory_order_relaxed)==NONE &&
                     index[k].compare_exchange_strong(before,slot,std::memory_order_release,
                                                       std::memory_order_relaxed)) return;
            }
        }
    };
    struct Shared {
        ReplyDB db;
        Grid grid;
        std::mutex guard;
        std::unordered_map<SupportKey,Id,SupportHash> supports;
        std::array<Shard,64> shards;
        static constexpr Id block=8192;
        std::atomic<Id> next{0}, charged{0};
        std::atomic<size_t> scratch_bytes{0}, identity_bytes{0};
        std::atomic<int> task{0}, stop{OK};
        struct Job { int j; Id outcome; };
        std::vector<Job> jobs;
        std::array<std::atomic<Id>,MAX_ACTIONS> pending;
        Cancel cancel;
        Id limit,mask,large_mask,split;
        using Slot=std::atomic<Id>;
        std::unique_ptr<Slot[]> index,overflow;
        std::atomic<Slot*> expanded{nullptr};
        std::once_flag expand;
        static std::unique_ptr<Slot[]> allocate(Id size) {
            std::unique_ptr<Slot[]> slots(new Slot[size]);
            for (Id i=0;i<size;++i) slots[i].store(EMPTY,std::memory_order_relaxed);
            return slots;
        }
        Slot *extra() {
            auto ptr=expanded.load(std::memory_order_acquire);
            if (ptr) return ptr;
            std::call_once(expand,[&]{
                overflow=allocate(large_mask+1);
                expanded.store(overflow.get(),std::memory_order_release);
            });
            return overflow.get();
        }
        std::vector<std::unique_ptr<Row[]>> pages;
        std::vector<std::unique_ptr<Joint[]>> joint;
        std::atomic<Id> dual_count{0};
        static constexpr Id TWO=1u<<26, ADDRESS=INDEX|TWO;
        std::array<std::array<Line,MAX_PREVIEW>,MAX_ACTIONS> plans{};
        std::array<int,MAX_ACTIONS> lengths{};
        std::array<Ledger,MAX_ACTIONS> ledgers{};
        explicit Shared(Id cap,Cancel cb,int horizon,int width,bool phone) :cancel(cb),limit(cap) {
            Id size=1024;
            while (size<limit*1.4 && size<(1u<<26)) size*=2;
            // Most medium-length requests need a fraction of the maximum
            // index. If a long tail fills it, start a second one. Published
            // rows are immutable and never moved under concurrent readers.
            large_mask=size-1;
            // The full table alone reserves 256 MiB. Shorter positions
            // rarely reach 1M states. Private observations on wide supports
            // make the longest requests much larger: reserve once in those
            // cases, avoiding a second probe on the hot path.
            bool wide=width>=50 && phone;
            int power=horizon>=24?(wide?26:24):horizon==23?(wide?25:23):
                      horizon==22?(wide?23:22):horizon==21?22:
                      horizon==20?21:horizon==19?20:19;
            Id initial=1u<<power;
            size=std::min(size,initial);
            mask=size-1;
            split=mask==large_mask?NONE:size/2;
            index=allocate(size);
            pages.resize((limit+block-1)/block+32);
            joint.resize(pages.size());
        }
        Id sequences(const SupportKey &bits) {
            std::lock_guard<std::mutex> lock(guard);
            auto res=supports.emplace(bits,Id(supports.size()));
            Id id=res.first->second;
            if (res.second) identity_bytes.fetch_add(144,std::memory_order_relaxed);
            if (db.index && res.second) {
                if(id>=200000) throw Abort{MEMORY_LIMIT};
                db.support[id]=&res.first->first;
            }
            return id;
        }
        Id posterior(const std::vector<Part> &parts) {
            Id j=PartsHash{}(parts)&63;
            Shard &sh=shards[j];
            std::lock_guard<std::mutex> lock(sh.guard);
            auto it=sh.ids.find(parts);
            if (it!=sh.ids.end()) return it->second;
            if (sh.ids.size()>=16384) throw Abort{MEMORY_LIMIT};
            Id id=Id(sh.ids.size())*64+j;
            auto added=sh.ids.emplace(parts,id);
            identity_bytes.fetch_add(128+sizeof(Part)*added.first->first.capacity(),std::memory_order_relaxed);
            if(db.index) db.posterior[id]=&added.first->first;
            return id;
        }
        Row &at(Id slot) {
            Id i=slot&INDEX;
            if (slot&TWO) return joint[i/block][i%block].primary;
            return pages[i/block][i%block];
        }
        const Row *probe(U64 key,U64 hash,Slot *index,Id mask) {
            Id k=Id(hash)&mask,tag=Id(hash>>32)&~ADDRESS;
            for (;;) {
                Id slot=index[k].load(std::memory_order_acquire);
                if (slot==EMPTY) return nullptr;
                if ((slot&~ADDRESS)==tag) {
                    const Row &r=at(slot);
                    if (r.key()==key) return &r;
                }
                k=(k+1)&mask;
            }
        }
        const Row *lookup(U64 key,U64 hash) {
            if (const auto *row=probe(key,hash,index.get(),mask)) return row;
            if (split!=NONE) {
                auto *more=expanded.load(std::memory_order_acquire);
                if (more) return probe(key,hash,more,large_mask);
            }
            return nullptr;
        }
    };
    Shared *pool=nullptr;
    std::vector<Id> support_ids;
    std::vector<Part> parts;
    Id cursor1=0,end1=0,cursor2=0,end2=0,credit=0,stored=0;
    size_t high_water=0;
    Id shared_id(Id h) {
        auto &current=belief(h);
        if (current.global!=NONE) return current.global;
        parts.clear();
        s.each(h,[&](const World &w,double p){
            if (support_ids.size()<=w.support) support_ids.resize(w.support+1,NONE);
            Id &id=support_ids[w.support];
            if (id==NONE) id=pool->sequences(s.support[w.support].key);
            parts.push_back({p,id,w.private_bits()});
        });
        Id global=pool->posterior(parts);
        if (pool->db.index) {
            if (restore_cache.size()<=global) restore_cache.resize(global+1,NONE);
            restore_cache[global]=h;
        }
        return current.global=global;
    }
    // Only the current scan can consult the old count. If there is no
    // reachable medicine the scan cannot affect this or any later choice.
    Id ignore_scan(Id h) {
        auto &slot=belief(h).without_scan;
        if (slot!=NONE) return slot;
        const auto &first=s.groups[h].w;
        bool same=true,different=false;
        Bucket b{};
        s.each(h,[&](World w,double q){
            if (w.cigs!=first.cigs || w.has(USED_MED)!=first.has(USED_MED)) same=false;
            different|=w.cigs!=-1 || w.has(USED_MED);
            w.cigs=-1;w.set(USED_MED,false);
            b.rows.push_back({w,q});
        });
        if (!same || !different) return slot=h;
        return slot=s.private_id(b,true);
    }
    // The current position has to be consumed before the dealer can
    // act. If the next dealer turn is skipped and the player is free,
    // at least two positions must pass first. Key the projection by
    // the guaranteed prefix length. Both serial and shared integer
    // searches use it, keeping the observation order reproducible.
    // For a suffix of length one the total fixes the only value;
    // for length two knowing either value fixes the other. At this
    // boundary the relevant dealer memory is just whether the suffix
    // is determined once its count is known. Integer weights apply per
    // sequence, so splitting a support copies q to each of its members.
    // Keep the joint distribution, including any nonuniform weights.
    Id player_private(Id h,bool skip=false) {
        auto &slot=skip?belief(h).on_skip:belief(h).on_turn;
        if (slot!=NONE) return slot;
        const auto &base=s.groups[h].w;
        int n=s.support[base.support].key.n;
        if (n<2 || n>(skip?4:3)) return slot=h;
        bool changed=false,valid=true;
        Bucket b{};
        s.each(h,[&](World w,double q){
            const auto &u=s.support[w.support];
            int totals[4]={-1,-1,-1,-1};
            changed|=u.size>1;
            u.each([&](int v) {
                unsigned bits=0;
                for(int j=0;j<n;++j) bits|=unsigned((v>>(n-j-1))&1)<<j;
                if ((w.known_mask&bits)!=w.live_mask || (w.known_mask>>n)) valid=false;
                int &before=totals[bits&(skip?3:1)];
                int count=bitcount(bits>>(skip?2:1));
                // The dealer uses the remaining total. Do not split if this
                // could change what one original hypothesis would predict.
                if (before!=-1 && before!=count) valid=false;
                before=count;
                // Two different suffix values require one clue. Homogeneous
                // suffixes and all one-position suffixes need none.
                unsigned tail=skip?12:6;
                unsigned mask=(n==(skip?4:3) && count==1 && (w.known_mask&tail))?tail:0;
                World t=w;
                changed|=w.known_mask!=mask;
                t.known_mask=mask;
                t.live_mask=bits&mask;
                // The ordinary projection is not used at n=4. Leave that
                // representation closed under deduced() too, so a private
                // no-op remains detectable by the same inert-action cache.
                if (n==4 && (!(bits&(~mask&15)) || !((~bits)&(~mask&15)))) {
                    t.known_mask=15;
                    t.live_mask=bits;
                }
                if (u.size>1) {
                    SupportKey k;k.n=n;k.add(v);
                    t.support=s.support.add(k);
                }
                for(auto &r:b.rows) if(r.w==t) {r.p+=q;return;}
                b.rows.push_back({t,q});
            });
        });
        if (!valid || !changed) return slot=h;
        U64 scale=U64(b.rows[0].p);
        for (Id j=1;scale>1 && j<b.rows.size();++j)
            scale=std::gcd(scale,U64(b.rows[j].p));
        if (scale>1) for(auto &row:b.rows) row.p/=scale;
        return slot=s.private_id(b,true);
    }
    void reduce(Position &p,Id &h) {
        if (!counts) return;
        U64 m=mine.bag[p.mine].bits,t=theirs.bag[p.theirs].bits;
        U64 accessible=t|(count(t,AD)?m:0);
        auto &meta=belief(h);
        bool last=meta.n==1;
        if (last || !count(accessible,CUFF)) p.set(REC_P,false);
        if (!count(m,CUFF) && !(count(m,AD)&&count(t,CUFF))) p.set(REC_D,false);
        // If the previous scan just remembered the public count, the
        // sentinel reads precisely that count. A stolen unit writes zero
        // from either representation when at most one unit was present.
        // ignore_scan itself verifies agreement of every private world.
        bool redundant=meta.scan>=0 &&
             ((meta.scan<=1 && meta.scan==count(t,CIG)) || p.dhp==1 ||
               (!p.has(TURN) && p.dhp==s.cfg.dealer_max_hp));
        if (meta.without_scan!=h && (redundant || !count(accessible,MED) || (last && p.has(TURN)))) {
            h=meta.without_scan!=NONE?meta.without_scan:ignore_scan(h);
            if (p.has(TURN)) h=player_private(h,p.has(CUFF_D) && !p.has(CUFF_P));
        } else if (p.has(TURN)) {
            bool skip=p.has(CUFF_D) && !p.has(CUFF_P);
            Id id=skip?meta.on_skip:meta.on_turn;
            h=id==NONE?player_private(h,skip):id;
        }
    }
    std::vector<Id> restore_cache;
    Id local_id(Id global) {
        if (restore_cache.size()<=global) restore_cache.resize(global+1,NONE);
        Id &id=restore_cache[global];
        if (id!=NONE) return id;
        Bucket b{};
        for (const auto &m:*pool->db.posterior[global]) {
            World w=s.groups[s.root].w;
            w.set_private(m.memory);
            w.support=s.support.add(*pool->db.support[m.support]);
            b.rows.push_back({w,m.p});
        }
        id=s.private_id(b,true);
        belief(id).global=global;
        return id;
    }
    Id db_cursor=0,db_edge=0;
    U64 db_added=0;
    U64 key_for(Position p,Id h) {
        return p.key(pool?shared_id(h):h);
    }
    void charge() {
        int reason=pool->stop.load(std::memory_order_relaxed);
        if (reason!=OK) throw Abort{reason};
        if (!(s.stats.nodes&8191)) {
            // Per-solve ceiling for the worker arenas in addition to the
            // hard row, observation and posterior limits. Count reserved
            // space and keep the high-water mark until all workers join.
            size_t bytes=sizeof(Id)*(restore_cache.capacity()+support_ids.capacity())+
                beliefs.bytes()+waves[0].bytes()+waves[1].bytes()+
                sizeof(Move)*moves.capacity()+sizeof(Reply)*replies.capacity()+
                sizeof(Test)*tests.capacity()+sizeof(Id)*reply_index.capacity()+
                56*predictions.size()+signal_space+(recent?RECENT*sizeof(Recent):0)+
                signal_buckets.capacity()*sizeof(Id)+sizeof(Signal)*signals.capacity()+
                sizeof(Member)*combined.rows.capacity()+
                (responses?BUFFER*sizeof(Row):0)+s.local_bytes()+sizeof(Part)*parts.capacity()+
                192*selected.size()+(hot_trace?HOT*sizeof(RecentTrace):0)+262144;
            if (bytes>high_water) {
                pool->scratch_bytes.fetch_add(bytes-high_water,std::memory_order_relaxed);
                high_water=bytes;
            }
            size_t reserved=(size_t(8)<<20)+pool->identity_bytes.load(std::memory_order_relaxed)+pool->db.bytes()+pool->grid.bytes+pool->scratch_bytes.load(std::memory_order_relaxed)+
                sizeof(Score)*pool->dual_count.load(std::memory_order_relaxed)+
                sizeof(Row)*pool->next.load(std::memory_order_relaxed)+sizeof(Id)*(pool->mask+1);
            if (pool->expanded.load(std::memory_order_relaxed)) reserved+=sizeof(Id)*(pool->large_mask+1);
            if (reserved>(size_t(1728)<<20)) throw Abort{MEMORY_LIMIT};
            if (pool->cancel) {
                int status=pool->cancel();
                if (status) throw Abort{status==MEMORY_LIMIT?MEMORY_LIMIT:CANCELLED};
            }
        }
        const Id amount=pool->charged.load(std::memory_order_relaxed)+4096>=pool->limit?1:256;
        Id base=pool->charged.fetch_add(amount,std::memory_order_relaxed);
        if (base>=pool->limit) throw Abort{NODE_LIMIT};
        credit=std::min(amount,pool->limit-base);
    }
    // Blocks have a single writer. Publishing a slot releases its row
    // and page pointer together; readers never see a partial answer.
    void publish(U64 key,U64 hash,const Score &r,int action,const Score *right=nullptr,int action2=0) {
        Id &cursor=right?cursor2:cursor1;
        Id &end=right?end2:end1;
        if (cursor==end) {
            cursor=pool->next.fetch_add(Shared::block,std::memory_order_relaxed);
            auto page=cursor/Shared::block;
            if (page>=pool->pages.size()) throw Abort{MEMORY_LIMIT};
            if (right) {
                pool->dual_count.fetch_add(Shared::block,std::memory_order_relaxed);
                pool->joint[page].reset(new Joint[Shared::block]);
            } else pool->pages[page].reset(new Row[Shared::block]);
            end=cursor+Shared::block;
        }
        Row current{key|(U64(action)<<59)|(U64(action2)<<54),r.value,r.cost};
        if (right) pool->joint[cursor/Shared::block][cursor%Shared::block]={current,*right};
        else pool->pages[cursor/Shared::block][cursor%Shared::block]=current;
        const bool extra=cursor>=pool->split;
        auto *idx=extra?pool->extra():pool->index.get();
        const Id bound=extra?pool->large_mask:pool->mask;
        Id k=Id(hash)&bound,tag=Id(hash>>32)&~Shared::ADDRESS;
        Id slot=tag|cursor|(right?Shared::TWO:0);
        for (;;) {
            Id old=idx[k].load(std::memory_order_acquire);
            if (old==EMPTY && idx[k].compare_exchange_strong(old,slot,
                        std::memory_order_acq_rel,std::memory_order_acquire)) {
                ++cursor; ++stored; return;
            }
            if ((old&~Shared::ADDRESS)==tag && pool->at(old).key()==key) return;
            k=(k+1)&bound;
        }
    }
    World world(Position p,Id h) {
        World w=s.groups[h].w;
        w.mine=mine.bag[p.mine].bits; w.theirs=theirs.bag[p.theirs].bits;
        w.flags|=p.flags; w.hp=p.hp; w.dhp=p.dhp;
        return w;
    }
    // A public forecast at a boundary depends on the bags and, only at
    // reload, the health counters and active multiplier. Stage and cap
    // are constant for this request. Never estimate a private world alone.
    std::unordered_map<Id,double> predictions;
    double continuation(Position p,Id h) {
        if (p.has(DEAD)) return -100.;
        if (p.has(WIN) && s.cfg.clear_win) return 100.;
        Id key=Id(p.mine)|(Id(p.theirs)<<8);
        if (p.has(WIN)) key|=1u<<25;
        else key|=(Id(p.hp)<<16)|(Id(p.dhp)<<20)|(Id(p.has(SAW_P|SAW_D))<<24);
        auto hit=predictions.find(key);
        if (hit!=predictions.end()) return hit->second;
        double score=s.forecast(world(p,h),NONE);
        if (predictions.size()<131072) predictions.emplace(key,score);
        return score;
    }
    double utility(Position p,Id h) {
        if (p.has(DEAD)) return -100.;
        if (p.has(WIN) && s.cfg.clear_win) return 100.;
        if (!pool) return s.cfg.forecast?continuation(p,h):s.heuristic(world(p,h));
        auto &cell=pool->grid.at(p,s.cfg.forecast!=nullptr);
        U64 bits=cell.load(std::memory_order_relaxed);
        double score;
        if (bits!=Grid::EMPTY_MARK) std::memcpy(&score,&bits,sizeof(score));
        else {
            auto w=world(p,h);
            score=s.cfg.forecast?s.forecast(w,NONE):s.heuristic(w);
            std::memcpy(&bits,&score,sizeof(bits));
            cell.store(bits,std::memory_order_relaxed);
        }
        return score;
    }
    template<bool Trace> Rating<Trace> endpoint(Position p,Id h) {
        if (s.cfg.forecast) {
            double score=utility(p,h);
            if constexpr (Trace)
                return finish(p,score,1.);
            else return {score,0.};
        }
        // Terminal utility is public in this mode. Preserve the exact
        // rounded member weights, including the compensated summation.
        double v=utility(p,h);
        [[maybe_unused]] double mass=1.;
        if (!counts && s.groups[h].multi!=NONE) {
            Sum z,m;
            s.each(h,[&](const World &,double q){z+=q*v; if constexpr (Trace) m+=q;});
            v=z; mass=m;
        }
        if constexpr (Trace)
            return finish(p,v,mass);
        else return {v,0.};
    }
    Private &belief(Id h) {
        if (h>=250000) throw Abort{MEMORY_LIMIT};
        Id page=h/Beliefs::SIZE;
        if (page>=beliefs.blocks.size()) {
            do {
                beliefs.blocks.emplace_back(new Private[Beliefs::SIZE]);
            } while (page>=beliefs.blocks.size());
        }
        Private &row=beliefs.blocks[page][h%Beliefs::SIZE];
        if (row.n<0) {
            const auto &first=s.groups[h].w;
            row.n=s.support[first.support].key.n;
            if (!first.has(USED_MED)) {
                row.scan=first.cigs;
                // ignore_scan() never changes a group whose first member
                // has no scan: either all are empty or they disagree.
                if (first.cigs<0) row.without_scan=h;
            }
            if (row.n<2 || row.n>3) row.on_turn=h;
            if (row.n<2 || row.n>4) row.on_skip=h;
        }
        return row;
    }
    // If the recorded positions account for the entire count of one
    // kind, every unknown position has the other kind. This stays true
    // on suffixes. Player flips cannot reach a dealer decision before
    // the flipped position is consumed. A dealer flip records its own
    // position. Never infer anything from a singleton support alone.
    void deduced(World &w) {
        const auto &u=s.support[w.support];
        int n=u.key.n;
        if (!n || u.size!=1) return;
        unsigned full=(1u<<n)-1, mask=w.known_mask;
        if ((mask&~full) || mask==full) return;
        unsigned value=0;
        for (int j=0;j<n;++j) value|=unsigned(u.live_at[j])<<j;
        if ((value&mask)!=w.live_mask) return;
        unsigned unknown=full^mask;
        if ((value&unknown)!=0 && (value&unknown)!=unknown) return;
        w.known_mask=full;
        w.live_mask=value;
    }
    // Integer weights per compatible sequence avoid making a new
    // posterior for each order in which the same evidence arrived.
    // In this pass only, the compact member field p stores a reduced
    // positive integer, exactly representable in binary64. We enter
    // from a single uniform support, so the initial weight is one.
    //
    // For a one-step transition of probability p, u and v are the
    // prior and successor support sizes (one for an empty suffix).
    // p*u/v has denominator dividing lcm(1..8) times lcm(1..7):
    // choose among at most eight slots, then at most seven positions.
    // With at most five positions at a folded turn, the second factor
    // drops to lcm(1..4). Labels include the length of every fold so
    // all rows of that signal have the same scale. The maximum mass
    // 2^47 * 10080^6 is below 2^128. Guard the grid and the next mass
    // before admitting either into the cache.
    using Wide=unsigned __int128;
    U64 unit=840;
    bool counts=false;
    // counts implies a single root hypothesis with constant quota offsets.
    // In one visible signal, support and private bits identify a full row.
    static U64 private_key(const World &w) {
        return (U64(w.support)<<32)|w.private_bits();
    }
    struct Weighted { World w; U64 token; Wide q; };
    static constexpr size_t MAX_SIGNAL_BYTES=size_t(80)<<20;
    struct Signal {
        World w;
        int label,depth;
        U64 path;
        Wide q;
        std::vector<Weighted> rows;
        // Multiple private observations may leave many hypotheses
        // with one public label. Preserve first occurrence order. Only
        // the search for an equivalent row changes for large groups.
        std::vector<Id> positions;
        Id width=0;
        Id locate(U64 token) const {
            Id i=Id(mix(token))&(width-1);
            while (positions[i]!=NONE && rows[positions[i]].token!=token)
                i=(i+1)&(width-1);
            return i;
        }
        bool matches(U64 key,double value) const {
            if (width) {
                Id i=positions[locate(key)];
                return i!=NONE && double(U64(rows[i].q))==value;
            }
            for (const auto &row:rows)
                if (row.token==key) return double(U64(row.q))==value;
            return false;
        }
        bool merge(U64 token,Wide quantity,size_t &space) {
            if (rows.size()<16) {
                for (auto &row:rows) if (row.token==token) {row.q+=quantity;return true;}
                return false;
            }
            if (2*rows.size()>=width) {
                auto old=positions.capacity();
                width=width?2*width:64;
                positions.assign(width,NONE);
                space+=(positions.capacity()-old)*sizeof(Id);
                if (space>MAX_SIGNAL_BYTES) throw Abort{MEMORY_LIMIT};
                for (Id i=0;i<rows.size();++i) positions[locate(rows[i].token)]=i;
            }
            auto &r=positions[locate(token)];
            if (r!=NONE) {rows[r].q+=quantity;return true;}
            r=Id(rows.size());
            return false;
        }
    };
    std::vector<Signal> signals;
    struct Recent {
        U64 signature;
        Id id,count;
    };
    static constexpr Id RECENT=32768;
    std::unique_ptr<Recent[]> recent;
    // The signature only locates a possible hit. All distinct rows and
    // their normalized integer weights must agree. At this point every
    // weight is <= 2^47, so conversion to double is lossless.
    Id recognize(Signal &b,Bucket &tmp,Wide g) {
        if (!recent) recent.reset(new Recent[RECENT]());
        U64 sum=0;
        for (auto &r:b.rows) {
            if (r.q==g) r.q=1;
            else if (g>1) r.q/=g;
            sum+=mix(r.token^(U64(r.q)*0xda942042e4dd58b5ULL));
        }
        auto &slot=recent[sum&(RECENT-1)];
        if (slot.signature==sum && slot.count==b.rows.size()) {
            bool equal=true;
            s.each(slot.id,[&](const World &w,double value) {
                if (equal) equal=b.matches(private_key(w),value);
            });
            if (equal) return slot.id;
        }
        tmp.rows.reserve(b.rows.size());
        for (const auto &r:b.rows) tmp.rows.push_back({r.w,double(U64(r.q))});
        Id id=s.private_id(tmp,true);
        slot={sum,id,Id(b.rows.size())};
        return id;
    }
    Id signal_mask=0;
    std::vector<Id> signal_buckets;
    bool signal_equal(const Signal &b,const World &w,int label) const {
        return b.label==label && b.w.same_visible(w) &&
            s.support[w.support].key.n==s.support[b.w.support].key.n;
    }
    Id signal_find(const World &w,int label) const {
        U64 hash=w.theirs+0xda942042e4dd58b5ULL*w.mine;
        hash^=U64(w.hp|Id(w.dhp)<<8|Id(w.flags&1023)<<16) ^ (U64(label)<<32);
        Id i=Id(mix(hash))&signal_mask;
        while (signal_buckets[i]!=NONE && !signal_equal(signals[signal_buckets[i]],w,label))
            i=(i+1)&signal_mask;
        return i;
    }
    Id signal_slot(size_t used,const World &w,int label) {
        if (used<10) {
            size_t i=0;
            while (i<used && !signal_equal(signals[i],w,label)) ++i;
            return Id(i);
        }
        if (used*2>signal_mask) {
            signal_mask=signal_mask?2*signal_mask+1:63;
            signal_buckets.assign(signal_mask+1,NONE);
            for(Id k=0;k<used;++k) {
                const auto &b=signals[k];
                signal_buckets[signal_find(b.w,b.label)]=k;
            }
        }
        auto &curr=signal_buckets[signal_find(w,label)];
        if (curr==NONE) curr=Id(used);
        return curr;
    }
    size_t signal_space=0;
    Bucket combined;
    unsigned nonempty(Id id) {return id?unsigned(s.support[id].size):1u;}
    static Wide divisor(Wide a,Wide b) {
        if (a==b || !b) return a;
        if (a==1 || b==1) return 1;
        while (b) {Wide c=a%b;a=b;b=c;}
        return a;
    }
    Wide factor(int n) {
        Wide result=1;
        while(n--) result*=unit;
        return result;
    }
    U64 relative(double p,unsigned before,unsigned after) {
        double v=(p*before)*unit/after;
        auto k=U64(v+.5);
        require(k>0 && k<=unit && std::abs(v-double(k))<1.e-7);
        return k;
    }
    void append(size_t &used,World w,int label,Wide q,int depth,bool dealer=false,U64 path=0) {
        bool omit=dealer && w.done();
        if (!omit) deduced(w);
        auto &v=signals;
        Id slot=signal_slot(used,w,label);
        if (slot==used) {
            if (used>=100000) throw Abort{MEMORY_LIMIT};
            if (used==v.size()) v.emplace_back();
            auto &b=v[used++];
            b.w=w;b.label=label;b.q=0;b.depth=depth;b.path=path;b.rows.clear();b.width=0;
        }
        auto &b=v[slot];
        require(b.depth==depth);
        if (path<b.path) { b.path=path; b.w=w; }
        b.q+=q*nonempty(w.support);
        if (omit) return;
        U64 token=private_key(w);
        if (b.merge(token,q,signal_space)) return;
        auto previous=b.rows.capacity();
        b.rows.push_back({w,token,q});
        signal_space+=(b.rows.capacity()-previous)*sizeof(Weighted);
        if (signal_space>MAX_SIGNAL_BYTES) throw Abort{MEMORY_LIMIT};
    }
    // Weights are integers per hidden sequence. When several private
    // paths of the same depth reach exactly the same world, the rest
    // of the folded turn is identical. Merge before expanding it again.
    // A path prefix retains the first depth-first occurrence, including
    // the original order of private hypotheses. Final bucket order is
    // restored before the first floating-point accumulation.
    struct BranchKey { World w; Wide q; U64 first; };
    struct Frontier {
        std::vector<BranchKey> rows;
        std::vector<Id> slots;
        Id mask=0;
        size_t bytes() const {
            return rows.capacity()*sizeof(BranchKey)+slots.capacity()*sizeof(Id);
        }
        void reset() {rows.clear();mask=0;}
        Id locate(const World &w) const {
            Id i=Id(mix((U64(w.support)|(U64(w.private_bits())<<24)) ^
                       (w.theirs*0xda942042e4dd58b5ULL+w.mine))) & mask;
            while (slots[i]!=NONE && !(rows[slots[i]].w==w)) i=(i+1)&mask;
            return i;
        }
        void add(const World &w,Wide q,U64 first) {
            if (rows.size()<10) {
                for(auto &r:rows) if(r.w==w) {r.q+=q;return;}
            } else {
                if (rows.size()*2>mask) {
                    mask=mask?2*mask+1:63;
                    slots.assign(mask+1,NONE);
                    for(Id i=0;i<rows.size();++i) slots[locate(rows[i].w)]=i;
                }
                auto &place=slots[locate(w)];
                if (place!=NONE) {rows[place].q+=q;return;}
                place=Id(rows.size());
            }
            if (rows.size()>=150000) throw Abort{MEMORY_LIMIT};
            rows.push_back({w,q,first});
        }
    } waves[2];
    void wave(const World &base,Id multi,int cap,size_t &used,size_t &work,Wide &total) {
        // 22 bits index the incoming hypothesis. Each of at most six
        // choices uses 7 bits; unused suffixes are zero. Increasing
        // numeric order therefore preserves depth-first encounter order.
        constexpr unsigned bits=7;
        require(cap<=6);
        U64 source=0;
        auto advance=[&](const World &w,Wide q,int depth,U64 prefix) {
            s.check_clock();
            if (++work>1500000) throw Abort{MEMORY_LIMIT};
            unsigned width=nonempty(w.support);
            unsigned branch=0;
            s.dealer(w,[&](const World &t,double p,int) {
                if (++work>1500000) throw Abort{MEMORY_LIMIT};
                ++branch;
                require(branch<(1u<<bits));
                U64 first=prefix|(U64(branch)<<(bits*(6-depth)));
                Wide step=q*relative(p,width,nonempty(t.support));
                if (depth<cap && !t.has(TURN) && !t.done()) waves[depth&1].add(t,step,first);
                else append(used,t,256+(base.hp-t.hp)*64+depth,step,depth,true,first);
            });
        };
        waves[1].reset();
        s.members_of(base,multi,[&](const World &w,double n) {
            U64 q=U64(n);
            require(q && double(q)==n && source<(1u<<22));
            total+=Wide(q)*nonempty(w.support);
            advance(w,q,1,(source++)<<(bits*6));
        });
        for (int depth=2;depth<=cap;++depth) {
            auto &prior=waves[1-(depth&1)].rows;
            if (prior.empty()) break;
            waves[depth&1].reset();
            for (const auto &r:prior) advance(r.w,r.q,depth,r.first);
        }
        std::sort(signals.begin(),signals.begin()+used,
            [](const Signal &a,const Signal &b){return a.path<b.path;});
    }
    void scan(const World &w,Wide q,int origin,int depth,int cap,size_t &used,size_t &work) {
        s.check_clock();
        if (++work>1500000) throw Abort{MEMORY_LIMIT};
        unsigned width=nonempty(w.support);
        s.dealer(w,[&](const World &t,double p,int label){
            if (++work>1500000) throw Abort{MEMORY_LIMIT};
            Wide next=q*relative(p,width,nonempty(t.support));
            if (cap && depth<cap && !t.has(TURN) && !t.done())
                scan(t,next,origin,depth+1,cap,used,work);
            else append(used,t,cap?256+(origin-t.hp)*64+depth:label,next,depth,true);
        });
    }
    template<class F> void visit(Position p,Id h,int a,F accept) {
        auto base=world(p,h);
        Id multi=s.groups[h].multi;
        if (!counts) {
            s.observations(base,multi,a,[&](Bucket &b) {accept(b,s.private_id(b));});
            return;
        }
        signal_mask=0;
        size_t used=0,work=0;
        Wide total=0;
        int cap=(!a && s.support[base.support].key.n<=s.cfg.fold_shells &&
                 bs::total(base.theirs)<=s.cfg.fold_items)?s.cfg.fold:0;
        if (cap) ++s.stats.folds;
        unit=cap?840*12:840*840;
        // Most turns have no large overlap. Build the two frontiers
        // only when multiple observations or a mixed prior can recur.
        if (cap>=3 && (count(base.theirs,PHONE)+(count(base.theirs,AD)?count(base.mine,PHONE):0)>=2 ||
                       (multi!=NONE && s.support[base.support].key.n>=4)))
            wave(base,multi,cap,used,work,total);
        else s.members_of(base,multi,[&](const World &w,double n){
            s.check_clock();
            unsigned width=nonempty(w.support);
            U64 q=U64(n);
            require(q && double(q)==n);
            total+=Wide(q)*width;
            if (a) s.player(w,a,[&](const World &t,double prob,int label){
                if (++work>1500000) throw Abort{MEMORY_LIMIT};
                append(used,t,label,Wide(q)*relative(prob,width,nonempty(t.support)),1);
            });
            else scan(w,q,w.hp,1,cap,used,work);
        });
        for (size_t i=0;i<used;++i) {
            auto &b=signals[i];
            auto &tmp=combined;
            tmp.w=b.w;tmp.label=b.label;tmp.p=double(b.q)/double(total*factor(b.depth));
            tmp.rows.clear();
            if (b.rows.size()>1) {
                Wide g=b.rows.front().q;
                for (size_t j=1;g>1 && j<b.rows.size();++j) g=divisor(g,b.rows[j].q);
                if (b.q/g>(Wide(1)<<47)) throw Abort{MEMORY_LIMIT};
                if (b.rows.size()>=4) {
                    s.stats.worlds+=b.rows.size();
                    accept(tmp,recognize(b,tmp,g));
                    continue;
                }
                for (const auto &row:b.rows)
                    tmp.rows.push_back({row.w,g==row.q?1.:double(U64(row.q/g))});
            }
            s.stats.worlds+=b.rows.size();
            accept(tmp,b.rows.empty()?h:s.private_id(tmp,true));
        }
    }

    Span outcomes(Position p,Id h,int a) {
        Private &info=belief(h);
        // Only seven distinct private transition kernels. Item ownership
        // and health changes are applied separately in follow(). A stolen
        // cigarette is special because it updates the remembered count.
        int item=a<OWN ? BEER : a-(a>=TAKE ? TAKE : OWN);
        static constexpr int effect[SLOTS]={1,0,3,1,6,1,1,4,5};
        auto &span=info.move[a==TAKE+CIG ? 2 : effect[item]];
        if (span.end) ++s.stats.branches;
        else {
            span.first=Id(moves.size());
            visit(p,h,a,[&](Bucket &bucket,Id next){
                if (moves.size()>=2000000) throw Abort{MEMORY_LIMIT};
                moves.push_back({bucket.p,next,std::uint8_t(bucket.label),!bucket.w.support});
            });
            span.end=Id(moves.size());
            require(span.end>span.first);
        }
        if (s.cfg.filter_inert && !(info.checked&(1<<a)) &&
              (a==OWN+CIG || a==OWN+GLASS || a==OWN+PHONE)) {
            info.checked|=1<<a;
            if (info.unchanged==NONE) {
                if (counts || s.groups[h].multi==NONE) info.unchanged=h;
                else {
                    Bucket b{};
                    s.each(h,[&](World w,double q){b.rows.push_back({w,q});});
                    info.unchanged=s.private_id(b);
                }
            }
            Id i=span.first;
            while (i<span.end && (moves[i].h==info.unchanged ||
                    (counts && player_private(moves[i].h)==info.unchanged))) ++i;
            if (i==span.end) info.inert|=1<<a;
        }
        return span;
    }
    Position follow(Position p,int a,const Move &m) {
        if (a>=TAKE) {p.mine-=mine.step[AD];p.theirs-=theirs.step[a-TAKE];}
        else if (a>=OWN) p.mine-=mine.step[a-OWN];
        s.player_counters(p,a,int(m.label),m.empty);
        return p;
    }
    template<bool Trace> Rating<Trace> player_q(Position p,int a,Span span,int ply) {
        Rating<Trace> out;
        out.cost=.01+(a>=TAKE?2:a>=OWN?1:0);
        if constexpr (Trace) {
            out.ledger.x[Ledger::PLAYER_SPENT]=a>=OWN;
            out.ledger.x[Ledger::PLAYER_STOLE]=a>=TAKE;
        }
        for (Id i=span.first;i<span.end;++i) {
            Move m=moves[i];
            Position child=follow(p,a,m);
            out.add(m.p,value<Trace>(child,m.h,ply+1));
        }
        return out;
    }
    template<class Output> void generate(Position p,Id h,Output &out) {
        visit(p,h,DEALER,[&](Bucket &bucket,Id next) {
            const auto &w=bucket.w;
            Position child{std::uint8_t(mine.index(w.mine)),std::uint8_t(theirs.index(w.theirs)),
                    w.hp,w.dhp,std::uint16_t(w.flags&1023)};
            if (out.size()>=2000000) throw Abort{MEMORY_LIMIT};
            out.push_back({bucket.p,next,child});
        });
    }
    // A chance subgraph has no choices until it returns control. Two
    // different public item orders often lead to the same subgraph in
    // a few steps. This worker-local cache is a hint, never a substitute
    // for the comparison of both inventories, counters and posterior.
    static constexpr Id BUFFER=32768;
    std::unique_ptr<Row[]> responses;
    Score cached_reply_score(Position p,Id h,int ply,Id id) {
        s.check_clock();
        if (!responses) responses.reset(new Row[BUFFER]());
        U64 key=p.key(id);
        Row &entry=responses[mix(key)&(BUFFER-1)];
        if (entry.packed==key) {++s.stats.hits;return entry.result();}
        Score score=dealer_q<false>(p,h,ply,id);
        entry={key,score.value,score.cost};
        return score;
    }
    bool reuse_kernel(Position p,Id h) {
        if (p.has(TURN) || !pool || !pool->db.index || !s.cfg.fold) return false;
        return kernel_only(p,belief(h).n);
    }
    // This changes storage only. For longer inputs without a dealer
    // steal, keep the usual individual signals and their order. No extra
    // observations are folded. Small bags have enough reuse to keep a
    // full score table as well as their transition kernels.
    bool kernel_only(Position p,int n) const {
        int t=theirs.bag[p.theirs].size;
        return (n<=s.cfg.fold_shells && t<=s.cfg.fold_items) ||
               (n>s.cfg.fold_shells && t>=4 && !count(theirs.bag[p.theirs].bits,AD));
    }
    template<bool Trace> Rating<Trace> dealer_q(Position p,Id h,int ply,Id incoming=NONE) {
        Rating<Trace> out;
        auto advance=[&](Position child,const Reply &r) {
            out.add(r.p,value<Trace>(child,r.id(),ply+1));
            if constexpr (Trace) {
                out.ledger.x[Ledger::DEALER_SPENT]+=r.p*(theirs.bag[p.theirs].size-theirs.bag[child.theirs].size);
                out.ledger.x[Ledger::DEALER_STOLE]+=r.p*(mine.bag[p.mine].size-mine.bag[child.mine].size);
            }
        };
        auto own=p.mine;
        auto health=p.hp;
        // These substitutions apply only to the transition cache.
        // The caller restores both real counters before scoring a child.
        U64 theirs_bits=theirs.bag[p.theirs].bits;
        U64 accessible=theirs_bits|(count(theirs_bits,AD)?mine.bag[own].bits:0);
        // A second damaging exchange in the same folded turn is
        // possible only through a skip. Recovery excludes another skip.
        // Shift a counter only when it cannot become terminal before
        // the very last possible hit. A dealer's own counter is also
        // observable to healing choices, so never shift it then.
        // With an incoming shared id, h can be the parent's local id.
        // In that case do not infer the new length from h.
        bool single=counts && (!s.cfg.fold || theirs.bag[p.theirs].size>s.cfg.fold_items ||
                              (incoming==NONE && belief(h).n>s.cfg.fold_shells));
        bool no_skip=!p.has(CUFF_P) && (p.has(REC_P) || !count(accessible,CUFF));
        int hits=no_skip?1:2;
        int extra=int(p.has(SAW_D))+count(theirs_bits,SAW)+
                  std::min(count(theirs_bits,AD),count(mine.bag[own].bits,SAW));
        // In a one-step transition no second decision can observe
        // the changed health counter. The label already specifies the
        // affected side and outcome. The multiplier is fixed before
        // that step, so even an overkill can be restored losslessly.
        int damage=single?1+int(p.has(SAW_D)):hits+std::min(hits,extra);
        if (single || ((counts || no_skip) && p.hp>=damage)) p.hp=std::uint8_t(damage+1);
        int dcorrection=0;
        if (counts && !count(accessible,CIG) && !count(accessible,MED) && (single||p.dhp>=damage)) {
            dcorrection=int(p.dhp)-damage-1;
            p.dhp=std::uint8_t(damage+1);
        }
        int correction=int(health)-int(p.hp);
        auto restore=[&](Position child) {
            child.hp=std::uint8_t(std::max(0,int(child.hp)+correction));
            child.dhp=std::uint8_t(std::max(0,int(child.dhp)+dcorrection));
            if (!child.dhp) child.flags=WIN;
            if (!child.hp) child.flags=DEAD;
            return child;
        };
        if (pool && pool->db.index) {
            auto &db=pool->db;
            p.mine=0;
            U64 key=p.key(incoming==NONE?shared_id(h):incoming);
            p.mine=own;
            Id slot=db.find(key,mine.bag[own].bits,mine);
            if (slot!=NONE) {
                ++s.stats.branches;
                auto t=db.tests[slot];
                for(Id i=t.span.first;i<t.span.end;++i) {
                    auto r=db.edges[i];
                    Position child=r.state();
                    child.mine+=int(own)-int(t.source());
                    child=restore(child);
                    if constexpr (!Trace) {
                        if (!child.done()) {
                            if (r.fast()) {
                                auto t=theirs.bag[child.theirs].bits, m=mine.bag[child.mine].bits;
                                if (!count(m,CUFF) && !(count(m,AD)&&count(t,CUFF))) child.set(REC_D,false);
                                out.add(r.p,cached_reply_score(child,h,ply+1,r.id()));
                                continue;
                            }
                            U64 k=child.key(r.id());
                            if(const auto *row=pool->lookup(k,mix(k))) {
                                ++s.stats.hits;
                                out.add(r.p,row->result());
                                continue;
                            }
                        }
                    }
                    Id local=child.done()?h:local_id(r.id());
                    advance(child,Reply(r.p,local,child));
                }
                return out;
            }
            if (incoming!=NONE) h=local_id(incoming);
            // Count construction of a new response kernel. Replaying one
            // that has already been built only changes public counters
            // and traverses its existing edges.
            if constexpr (!Trace) {
                if (reuse_kernel(p,h)) {
                    if (!credit) charge();
                    --credit;
                    ++s.stats.nodes;
                }
            }
            auto &children=scratch[ply];
            children.clear();
            s.observed=0;
            generate(p,h,children);
            // A worker with no remaining test records cannot publish
            // any more edges. Do not allocate unreachable ranges.
            Id first=db_cursor==NONE?NONE:db.edges.range(db_edge,Id(children.size()));
            if (first!=NONE) {
                Id j=db.tests.range(db_cursor,1);
                if (j!=NONE) {
                    Id k=first;
                    for (const auto &r:children) {
                        auto c=r.state();
                        Id next=0;
                        bool fast=false;
                        if (!c.done()) {
                            // No item in the other bag can affect the posterior
                            // projection without a remaining steal. Only the
                            // flag dependent on that bag must stay raw.
                            Id id=r.id();
                            if (!count(theirs.bag[c.theirs].bits,AD)) {
                                auto copy=c;
                                reduce(copy,id);
                                // With no access to our bag, REC_P no
                                // longer depends on the original sender.
                                // REC_D still does, so leave it raw.
                                c.set(REC_P,copy.has(REC_P));
                                fast=!c.has(TURN) && s.cfg.fold &&
                                    kernel_only(c,s.support[s.groups[id].w.support].key.n);
                            }
                            next=shared_id(id);
                        }
                        auto item=Reply(r.p,next,c);
                        if (fast) item.packed|=U64(1)<<34;
                        db.edges[k++]=item;
                    }
                    db.tests[j]={key,s.observed|(U64(own)<<56),{first,k}};
                    db.publish(j);
                    db_added+=children.size();
                }
            }
            for(const auto &r:children) advance(restore(r.state()),r);
            return out;
        }
        p.mine=0;
        U64 key=p.key(h);
        p.mine=own;
        if ((tests.size()+1)*10>=reply_index.size()*7) grow_replies();
        Id pos=Id(mix(key))&Id(reply_index.size()-1);
        U64 bag=mine.bag[own].bits;
        while (reply_index[pos]!=NONE) {
            const auto &r=tests[reply_index[pos]];
            if (r.key==key && !((bag^mine.bag[r.source()].bits)&r.access)) break;
            pos=(pos+1)&Id(reply_index.size()-1);
        }
        if (reply_index[pos]==NONE) {
            if (replies.size()>=1500000 || tests.size()>=500000) {
                auto &children=scratch[ply];
                children.clear();
                generate(p,h,children);
                for (const auto &next:children)
                    advance(restore(next.state()),next);
                return out;
            }
            s.observed=0;
            Id start=Id(replies.size());
            generate(p,h,replies);
            reply_index[pos]=Id(tests.size());
            tests.push_back({key,s.observed|(U64(own)<<56),{start,Id(replies.size())}});
        } else ++s.stats.branches;
        auto t=tests[reply_index[pos]];
        for (Id i=t.span.first;i<t.span.end;++i) {
            auto next=replies[i];
            auto state=next.state();
            state.mine+=int(own)-int(t.source());
            advance(restore(state),next);
        }
        return out;
    }
    std::unordered_map<U64,Traced> selected;
    // Once a worker exhausts its trace cache, keep accepting recent
    // policies. Repeated observations often lead to the same child.
    // Keeping only the first entries can otherwise replay that entire
    // continuation for every combination of observations.
    // A live position has positive health and cannot have key zero.
    struct RecentTrace { U64 key=0; Traced outcome; };
    static constexpr Id HOT=32768;
    std::unique_ptr<RecentTrace[]> hot_trace;
    Traced trace(Position p,Id h,U64 key,U64 hash,int ply) {
        s.check_clock();
        U64 local=p.key(h);
        const Id slot=Id(mix(local))&(HOT-1);
        if (hot_trace && hot_trace[slot].key==local) return hot_trace[slot].outcome;
        auto it=selected.find(local);
        if (it!=selected.end()) return it->second;
        auto r=find(key,hash);
        Row copy;
        if (!r) r=committed(p,key,copy);
        require(r!=nullptr);
        int a=r->best();
        auto out = a ? player_q<true>(p,a,outcomes(p,h,a),ply) : dealer_q<true>(p,h,ply);
        require(out.cost==r->cost && out.value==r->value);
        if (selected.size()<25000) selected.emplace(local,out);
        else {
            if (!hot_trace) hot_trace.reset(new RecentTrace[HOT]);
            hot_trace[slot]={local,out};
        }
        return out;
    }
    template<bool Trace> Rating<Trace> value(Position p,Id h,int ply) {
        if (p.done()) return endpoint<Trace>(p,h);
        require(ply<=24);
        reduce(p,h);
        // A shared dealer kernel is one chance subgraph. A particular
        // score still depends on both inventories and both health counters.
        if (reuse_kernel(p,h)) {
            if constexpr (!Trace) return cached_reply_score(p,h,ply,shared_id(h));
            s.check_clock();
            return dealer_q<Trace>(p,h,ply);
        }
        U64 key=key_for(p,h),hash=mix(key);
        if constexpr (Trace) return trace(p,h,key,hash,ply);
        else return evaluate(p,h,key,hash,ply);
    }
    // For integer posteriors the subtree is a convex combination of
    // terminal utilities. If even its best possible score ties a
    // cheaper, earlier action, the remaining actions cannot improve it.
    bool competitive(Position p,int a,Span span,int ply,Score best,double cap,Score &r) {
        r.cost=.01+(a>=TAKE?2:a>=OWN?1:0);
        double mass=1.;
        for (Id i=span.first;i<span.end;++i) {
            Move m=moves[i];
            r.add(m.p,value<false>(follow(p,a,m),m.h,ply+1));
            mass-=m.p;
            if (i+1<span.end && r.value+mass*cap+1.e-6<best.value) return false;
        }
        return true;
    }
    // Before a consuming choice, the player's multiplier changes neither
    // the information set nor the other available item effects. A state
    // still holding this item must evaluate the committed state as one
    // of its legal actions. Reuse one traversal for both, retaining both
    // sets of scores and decisions. The item taken from the other side
    // and the consuming choices are evaluated separately. The original
    // tie order still applies when we insert the deferred candidate.
    struct Best {
        Score score;
        int action=0, order=0;
        long long rank=std::numeric_limits<long long>::min();
        void offer(const Score &row,int a,int i,long long ceiling) {
            auto r=std::min(ceiling,decimal_units(row.value,100000000ULL));
            if (r<rank) return;
            if (r==rank) {
                auto k=cost_rank(row.cost), prev=cost_rank(score.cost);
                if (k>prev || (k==prev && i>=order)) return;
            }
            score=row;
            action=a;
            order=i;
            rank=r;
        }
    };
    bool pair_commits=false;
    int saw_count=0;
    bool pairable(Position p) const {
        return pair_commits && p.has(TURN) && !p.has(SAW_P) && count(mine.bag[p.mine].bits,SAW);
    }
    const Row *committed(Position p,U64 key,Row &copy) {
        if (!pair_commits || !p.has(TURN) || !p.has(SAW_P) ||
            count(mine.bag[p.mine].bits,SAW)>=saw_count) return nullptr;
        U64 other=(key^(U64(SAW_P)<<24))+mine.step[SAW];
        if (auto *first=pool->lookup(other,mix(other))) {
            auto score=alternate(first);
            copy={key|(U64(first->alternate())<<59),score.value,score.cost};
            return &copy;
        }
        return nullptr;
    }
    Score paired(Position p,Id h,U64 key,U64 hash,int ply,Score *second) {
        if (auto *first=pool->lookup(key,hash)) {
            ++s.stats.hits;
            if (second) *second=alternate(first);
            return first->result();
        }
        if (!credit) charge();
        --credit; ++s.stats.nodes;
        s.check_clock();
        Position q=p;
        q.set(SAW_P);
        q.mine-=mine.step[SAW];
        Best base,used;
        unsigned actions=available(p);
        auto &info=belief(h);
        double cap=s.cfg.clear_win || s.cfg.forecast?100.:130.;
        long long ceiling=static_cast<long long>(cap)*100000000LL;
        int deferred=-1;
        for (;actions;actions&=actions-1) {
            int i=__builtin_ctz(actions),a=to_action(i);
            if (a==OWN+SAW) {deferred=i;continue;}
            auto span=outcomes(p,h,a);
            if ((info.inert&(1<<a)) && (a!=OWN+CIG || p.hp==s.cfg.max_hp)) continue;
            if (a==TAKE+SAW) {
                base.offer(player_q<false>(p,a,span,ply),a,i,ceiling);
                continue;
            }
            Score one,two;
            one.cost=two.cost=.01+(a>=TAKE?2:a>=OWN?1:0);
            double mass=1.;
            bool keep1=true,keep2=true;
            for (Id j=span.first;j<span.end;++j) {
                Move m=moves[j];
                Position child=follow(p,a,m);
                if (a<OWN || child.done()) {
                    if (keep1) one.add(m.p,value<false>(child,m.h,ply+1));
                    if (keep2) two.add(m.p,value<false>(follow(q,a,m),m.h,ply+1));
                } else {
                    Id id=m.h;
                    reduce(child,id);
                    U64 next=key_for(child,id);
                    Score right;
                    auto left=paired(child,id,next,mix(next),ply+1,&right);
                    one.add(m.p,left);
                    two.add(m.p,right);
                }
                if (j+1<span.end) {
                    mass-=m.p;
                    if (base.action && one.value+mass*cap+1.e-6<base.score.value) keep1=false;
                    if (used.action && two.value+mass*cap+1.e-6<used.score.value) keep2=false;
                    if (!keep1 && !keep2) break;
                }
            }
            if (keep1) base.offer(one,a,i,ceiling);
            if (keep2) used.offer(two,a,i,ceiling);
        }
        require(used.action && deferred>=0);
        base.offer({used.score.value,1.01+used.score.cost},OWN+SAW,deferred,ceiling);
        publish(key,hash,base.score,base.action,&used.score,used.action);
        if (second) *second=used.score;
        return base.score;
    }
    Score evaluate(Position p,Id h,U64 key,U64 hash,int ply) {
        if (pairable(p)) return paired(p,h,key,hash,ply,nullptr);
        if (const auto *r=find(key,hash)) {++s.stats.hits;return r->result();}
        Row copy;
        if (const auto *r=committed(p,key,copy)) {++s.stats.hits;return r->result();}
        if (pool) {if (!credit) charge(); --credit;}
        else if (s.stats.nodes>=Id(s.cfg.node_limit)) throw Abort{NODE_LIMIT};
        ++s.stats.nodes;
        s.check_clock();
        Score best;
        int chosen=0;
        if (!p.has(TURN)) best=dealer_q<false>(p,h,ply);
        else {
            unsigned actions=available(p);
            auto &info=belief(h);
            long long best_key=std::numeric_limits<long long>::min();
            double cap=s.cfg.clear_win || s.cfg.forecast?100.:130.;
            long long ceiling=static_cast<long long>(cap)*100000000LL;
            for (;actions;actions&=actions-1) {
                int i=__builtin_ctz(actions),a=to_action(i);
                if (counts && best_key==ceiling && best.cost<=.01+(a>=TAKE?2:a>=OWN?1:0)) break;
                auto span=outcomes(p,h,a);
                if ((info.inert&(1<<a)) && (a!=OWN+CIG || p.hp==s.cfg.max_hp)) continue;
                Score row;
                if (counts && chosen && span.end-span.first>1) {
                    if (!competitive(p,a,span,ply,best,cap,row)) continue;
                } else row=player_q<false>(p,a,span,ply);
                long long rank=decimal_units(row.value,100000000ULL);
                if (counts) rank=std::min(ceiling,rank);
                if (rank>best_key || (rank==best_key && cost_rank(row.cost)<cost_rank(best.cost))) {
                    best_key=rank; best=row; chosen=a;
                }
            }
        }
        save(key,hash,best,chosen);
        return best;
    }
    void preview(Position p,Id h,int a) {
        int length=0,move=a;
        while (length<MAX_PREVIEW-1) {
            auto r=outcomes(p,h,move);
            if (r.end-r.first!=1) break;
            auto m=moves[r.first];
            p=follow(p,move,m); h=m.h;
            if (p.done() || !p.has(TURN)) break;
            reduce(p,h);
            U64 key=key_for(p,h);
            auto row=find(key,mix(key));
            Row copy;
            if (!row) row=committed(p,key,copy);
            if (!row || !row->best()) break;
            move=row->best();
            s.previews[a][length]={value<true>(p,h,length+1),move,0};
            ++length;
        }
        s.lengths[a]=length;
    }
public:
    explicit FullSearch(Solver &solver):s(solver){}
    void run(int *actions,int n,double seconds,Result *out,Shared *schedule=nullptr) {
        s.validate_actions(actions,n);
        require(!s.cfg.quota && (!s.cfg.forecast || s.cfg.forecast->mode==3) && !s.boundary);
        if (!pool && !schedule) s.start_budget(seconds);
        const auto &w=s.groups[s.root].w;
        Position p{std::uint8_t(mine.init(w.mine)),std::uint8_t(theirs.init(w.theirs)),
                   w.hp,w.dhp,std::uint16_t(w.flags&1023)};
        Bucket b{};
        s.each(s.root,[&](World t,double q){b.rows.push_back({t,q});});
        counts=s.cfg.integer_weights && b.rows.size()==1 && s.cfg.fold<=6 && s.cfg.fold_shells<=5;
        saw_count=count(w.mine,SAW);
        pair_commits=pool && pool->db.index && counts && saw_count && !p.has(SAW_P);
        if (counts) deduced(b.rows.front().w);
        Id h=s.private_id(b,true);

        if (schedule) {
            // Distribute the widest root observations. The last worker
            // sums the children again in their original order using the
            // shared table, before publishing a trace and full preview.
            for (int j=0;j<n;++j) {
                if (actions[j]!=OWN+PHONE && actions[j]!=TAKE+PHONE) {
                    schedule->jobs.push_back({j,NONE});
                    continue;
                }
                auto span=outcomes(p,h,actions[j]);
                auto size=span.end-span.first;
                schedule->pending[j].store(size,std::memory_order_relaxed);
                for (Id branch=0;branch<size;++branch) schedule->jobs.push_back({j,branch});
            }
            return;
        }
        auto evaluate_root=[&](int j) {
            int a=actions[j];
            auto span=outcomes(p,h,a);
            auto score=player_q<false>(p,a,span,0);
            auto traced=player_q<true>(p,a,span,0);
            s.ledgers[a]=traced.ledger;
            out[j]=traced;
            require(out[j].cost==score.cost && out[j].value==score.value);
            preview(p,h,a);
        };
        if (pool) {
            for (;;) {
                int index=pool->task.fetch_add(1);
                if (index>=int(pool->jobs.size()) || pool->stop!=OK) break;
                auto job=pool->jobs[index];
                int j=job.j,a=actions[j];
                if (job.outcome!=NONE) {
                    auto span=outcomes(p,h,a);
                    Id i=span.first+job.outcome;
                    require(i<span.end);
                    Move m=moves[i];
                    value<false>(follow(p,a,m),m.h,1);
                    if (pool->pending[j].fetch_sub(1,std::memory_order_acq_rel)!=1) continue;
                }
                evaluate_root(j);
                pool->plans[a]=s.previews[a];
                pool->lengths[a]=s.lengths[a];
                pool->ledgers[a]=s.ledgers[a];
            }
            return;
        }
        resize(1024);
        for (int i=0;i<n;++i) evaluate_root(i);
        s.check_clock(true);
    }
    static void run_many(Solver &owner,const Input *inputs,int size,int *actions,
            int n,double seconds,Result *out,Stats &stats,int threads) {
        owner.validate_actions(actions,n);
        require(!owner.cfg.quota && (!owner.cfg.forecast || owner.cfg.forecast->mode==3) && !owner.boundary);
        require(threads>=1 && threads<=16 && Id(owner.cfg.node_limit)<=MAX_NODES);
        threads=std::min(threads,n);
        owner.start_budget(seconds);
        const auto &root=owner.groups[owner.root].w;
        int horizon=owner.support[root.support].key.n+total(root.mine)+total(root.theirs);
        Shared table(owner.cfg.node_limit,owner.cancel,horizon,
                     owner.support[root.support].size,count(root.theirs,PHONE)>0);
        table.grid.init(root,owner.cfg);
        if (owner.cfg.integer_weights && horizon>=22 && size==1 && owner.cfg.fold<=6 && owner.cfg.fold_shells<=5) table.db.init();
        if (table.db.index) FullSearch(owner).run(actions,n,seconds,out,&table);
        else for (int j=0;j<n;++j) table.jobs.push_back({j,NONE});
        std::array<Stats,16> parts{};
        auto run=[&](int tid) noexcept {
            auto abort=[&](int status){
                int ok=OK;
                table.stop.compare_exchange_strong(ok,status);
            };
            try {
                Solver local(owner.cfg,inputs,size,nullptr,nullptr);
                local.deadline=owner.deadline;
                local.shared_stop=&table.stop;
                FullSearch pass(local);
                pass.pool=&table;
                try { pass.run(actions,n,seconds,out); }
                catch (...) {parts[tid]=pass.counters();throw;}
                parts[tid]=pass.counters();
            } catch (const Abort &e) {abort(e.reason);}
              catch (const std::bad_alloc &) {abort(MEMORY_LIMIT);}
              catch (...) {abort(ERROR);}
        };
        std::array<std::thread,15> jobs;
        int spawned=0;
        try {
            for (int i=1;i<threads;++i) {
                jobs[spawned]=std::thread(run,i);
                ++spawned;
            }
            run(0);
        } catch (...) {
            table.stop.store(MEMORY_LIMIT);
        }
        for (int i=0;i<spawned;++i) jobs[i].join();
        stats={};
        for (auto &r:parts) {
            stats.nodes+=r.nodes; stats.hits+=r.hits;
            stats.worlds+=r.worlds; stats.branches+=r.branches;
            stats.folds+=r.folds; stats.groups+=r.groups; stats.edges+=r.edges;
            stats.exact+=r.exact; stats.memo+=r.memo;
            stats.distributions+=r.distributions; stats.members+=r.members;
        }
        if (table.stop!=OK) throw Abort{table.stop.load()};
        owner.check_clock(true);
        owner.previews=table.plans;
        owner.lengths=table.lengths;
        owner.ledgers=table.ledgers;
    }
    Stats counters() const {
        Stats st=s.counters();
        st.exact=st.memo=pool?stored:rows.size;
        st.edges=moves.size()+replies.size()+db_added;
        return st;
    }
};
} // namespace bs
