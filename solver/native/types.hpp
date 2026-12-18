#pragma once
// Private data for a single search. Public position fields arrive through the C ABI;
// the library has no file, process, game or network access.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bs {
using U64 = std::uint64_t;
using Id = std::uint32_t;
using Clock = std::chrono::steady_clock;
constexpr Id NONE = ~Id(0);
constexpr int MAX_ACTIONS = 21; // TAKE + GLASS is action 20
constexpr int MAX_PREVIEW = 8;
constexpr int SLOTS = 9;
enum Item : int { AD, BEER, PHONE, CIG, MED, CUFF, SAW, INV, GLASS };
enum Action : int { DEALER = 0, SELF = 1, OTHER = 2, OWN = 3, TAKE = 12 };
constexpr int player_order[] = {BEER, CIG, SAW, CUFF, GLASS, PHONE, MED, INV, AD};
enum Flags : int { TURN=1, CUFF_P=2, CUFF_D=4, REC_P=8, REC_D=16, SAW_P=32,
                   SAW_D=64, WIN=128, DEAD=256, RELOAD=512, USED_MED=1024, USED_SAW=2048 };
enum Status : int { OK, NODE_LIMIT, TIME_LIMIT, CANCELLED, MEMORY_LIMIT, BAD_INPUT, ERROR };
struct Abort { int reason; };

// All fields crossing ctypes use fixed-width scalars. The Python wrapper checks
// version and structure sizes before the first search, even for cached binaries.
struct Input {
    double weight;
    std::int32_t hp, dhp, flags, known_mask, live_mask, known, target, cigs;
    std::int32_t mine[SLOTS], theirs[SLOTS], my_delta[SLOTS], dealer_delta[SLOTS];
    std::int32_t n, count, sequences[256];
};
// Optional in-process evaluators. The Python owner validates and retains the
// arrays. Null in the standard game policy and in the reference benchmarks.
constexpr int FEATURES=70;
struct Split {
    double value;
    std::int32_t feature, left, right;
};
struct Fit {
    double bias, weights[FEATURES];
    const Split *nodes;
    const std::int32_t *roots;
    std::int32_t trees, size;
};
struct Forecast {
    Fit boundary, open;
    std::int32_t mode;
    double intercept, slope, carry, stage3;
};
struct Config {
    double reserve, unit_p, unit_d, hp_unit, dhp_unit, mean, prices[SLOTS], deal[9];
    std::int32_t max_hp, dealer_max_hp, stage, load, repeat_n, repeat_draw;
    std::int32_t fold, fold_shells, fold_items, option, deal_on, clear_win, filter_inert, quota;
    std::int32_t memo_limit, max_groups, node_limit, deep, integer_weights;
    const Forecast *forecast;
};
struct Result {
    double value=0, cost=0, win=0, death=0, reload=0, unknown=0;
    void add(double p, const Result &r) {
        value += p*r.value; cost += p*r.cost;
        win += p*r.win; death += p*r.death; reload += p*r.reload; unknown += p*r.unknown;
    }
};
struct Ledger {
    enum Index { PLAYER_SPENT, PLAYER_STOLE, DEALER_SPENT, DEALER_STOLE,
                 WON_MINE, WON_THEIRS, WON_VALUE, RELOAD_MINE, RELOAD_THEIRS, RELOAD_VALUE, N };
    double x[N]{};
    void add(double p,const Ledger &other) {
        for(int i=0;i<N;++i) x[i]+=p*other.x[i];
    }
};
struct Line {
    Result q;
    std::int32_t action, reserved;
};
struct Stats {
    std::uint64_t nodes, hits, cutoffs, worlds, branches, folds, groups, edges, exact, memo;
    std::uint64_t distributions, members;
};
using Cancel = int (*)();
using BoundaryFn = double (*)(int, int, int, int, U64, U64, U64, U64);

inline U64 mix(U64 x) {
    x ^= x>>30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x>>27; x *= 0x94d049bb133111ebULL;
    return x ^ (x>>31);
}
inline int count(U64 bag, int item) { return int((bag >> (item*4)) & 15); }
inline int total(U64 bag) {
    bag = (bag & 0x0f0f0f0f0fULL) + ((bag>>4) & 0x0f0f0f0f0fULL);
    return int((bag * 0x0101010101ULL >> 32) & 255);
}
inline U64 one(int item) { return U64(1) << (item*4); }
// Signed offset = quota counter - inventory. Ordinary item use preserves it.
inline U64 quota_unit(int item) { return U64(1) << (7*item); }
inline int bitcount(unsigned x) { return __builtin_popcount(x); }
inline void require(bool condition) { if (!condition) throw Abort{BAD_INPUT}; }

struct World {
    U64 mine=0, theirs=0, my_delta=0, dealer_delta=0;
    Id support=0;
    std::uint16_t flags=0;
    std::uint8_t hp=0, dhp=0, known_mask=0, live_mask=0;
    std::int8_t known=-1, target=0, cigs=-1;
    bool has(int f) const { return (flags & f)!=0; }
    void set(int f, bool on=true) { if (on) flags|=f; else flags &= ~f; }
    bool done() const { return has(WIN | DEAD | RELOAD) || !support; }
    void learn(int pos, int value) {
        known_mask |= 1<<pos;
        live_mask = (live_mask & ~(1<<pos)) | (value<<pos);
    }
    void shift() { known_mask >>= 1; live_mask >>= 1; known=-1; }
    void reload() {
        set(CUFF_P|CUFF_D|REC_P|REC_D, false);
        set(TURN|RELOAD);
    }
    int scanned() const { return count(theirs,CIG)+(count(theirs,AD) ? count(mine,CIG) : 0); }
    bool same_visible(const World &r) const {
        return hp==r.hp && dhp==r.dhp && ((flags^r.flags)&1023)==0 &&
            mine==r.mine && theirs==r.theirs;
    }
    U64 meta() const {
        return U64(support) | (U64(flags)<<32) | (U64(hp)<<48) | (U64(dhp)<<56);
    }
    U64 memory() const {
        return known_mask | U64(live_mask)<<8 | U64(known+1)<<16 | U64(target)<<18 |
            U64(cigs+1)<<20;
    }
    Id private_bits() const {
        return Id(memory())|(Id(flags>>10)<<26);
    }
    void set_private(Id bits) {
        known_mask=std::uint8_t(bits);
        live_mask=std::uint8_t(bits>>8);
        known=int((bits>>16)&3)-1;
        target=(bits>>18)&3;
        cigs=int((bits>>20)&31)-1;
        flags=(flags&1023)|std::uint16_t((bits>>26)<<10);
    }
    U64 hash() const {
        return mix(meta() ^ mix(mine+0x1000000000ULL*memory()) ^
                   mix(theirs+0xda942042e4dd58b5ULL) ^ mix(my_delta+23*dealer_delta));
    }
    bool operator==(const World &r) const {
        return meta()==r.meta() && mine==r.mine && theirs==r.theirs &&
            memory()==r.memory() && my_delta==r.my_delta && dealer_delta==r.dealer_delta;
    }
    bool operator<(const World &r) const {
        if (meta()!=r.meta()) return meta()<r.meta();
        if (mine!=r.mine) return mine<r.mine;
        if (theirs!=r.theirs) return theirs<r.theirs;
        if (memory()!=r.memory()) return memory()<r.memory();
        if (my_delta!=r.my_delta) return my_delta<r.my_delta;
        return dealer_delta<r.dealer_delta;
    }
};

struct Member {
    World w;
    double p;
    bool operator==(const Member &r) const {return p==r.p && w==r.w;}
};
struct SupportKey {
    std::array<U64,4> bits{};
    int n=0;
    bool operator==(const SupportKey &b) const {return n==b.n && bits==b.bits;}
    void add(int v) {bits[v>>6] |= U64(1)<<(v&63);}
};
struct SupportHash {
    size_t operator()(const SupportKey &k) const {
        return mix(k.bits[0]+31*k.bits[1]+131*k.bits[2]+1009*k.bits[3]+k.n);
    }
};
struct Support {
    SupportKey key;
    int size=0, first_live=0, current_live=0;
    std::uint16_t live_at[8]{};
    Id filtered[16], popped[2], flipped=NONE;
    template<class F> void each(F visit) const {
        for (int i=0; i<4; ++i) {
            for (auto word=key.bits[i]; word; word &= word-1) {
                visit((i<<6) + __builtin_ctzll(word));
            }
        }
    }
    explicit Support(const SupportKey &k) : key(k) {
        std::fill(filtered,filtered+16,NONE);
        popped[0]=popped[1]=NONE;
        each([&](int v) {
            if (!size) first_live=bitcount(v);
            ++size;
            current_live+=v>>(key.n-1);
            for (int pos=0;pos<key.n;++pos)
                live_at[pos]+=(v>>(key.n-1-pos))&1;
        });
    }
};
class Supports {
    std::deque<Support> rows;
    std::unordered_map<SupportKey,Id,SupportHash> map;
public:
    Supports() { rows.emplace_back(SupportKey{}); }
    const Support &operator[](Id i) const { return rows[i]; }
    size_t bytes() const {
        return rows.size()*(sizeof(Support)+128)+map.bucket_count()*sizeof(void*);
    }
    Id add(const SupportKey &key) {
        if (!key.n || !(key.bits[0]|key.bits[1]|key.bits[2]|key.bits[3])) return 0;
        auto it=map.find(key);
        if (it!=map.end()) return it->second;
        if (rows.size()>=200000) throw Abort{MEMORY_LIMIT};
        Id id=Id(rows.size());
        rows.emplace_back(key); map.emplace(key,id);
        return id;
    }
    Id filter(Id id, int pos, int bit) {
        auto &r=rows[id];
        Id &cached=r.filtered[2*pos+bit];
        if (cached!=NONE) return cached;
        SupportKey out; out.n=r.key.n;
        int shift=out.n-1-pos;
        r.each([&](int v){if (((v>>shift)&1)==bit) out.add(v);});
        return cached=add(out);
    }
    Id pop(Id id, int bit) {
        auto &r=rows[id];
        if (r.key.n<=1) return 0;
        Id &cached=r.popped[bit];
        if (cached!=NONE) return cached;
        SupportKey out; out.n=r.key.n-1;
        rows[filter(id,0,bit)].each([&](int v){out.add(v&((1<<out.n)-1));});
        return cached=add(out);
    }
    Id flip(Id id) {
        auto &r=rows[id];
        if (r.flipped!=NONE) return r.flipped;
        SupportKey out; out.n=r.key.n;
        r.each([&](int v){out.add(v^(1<<(out.n-1)));});
        return r.flipped=add(out);
    }
};
struct Actions {
    int values[MAX_ACTIONS]{}, n=0;
    void add(int a) { values[n++]=a; }
};
inline bool permitted(const World &w, int i) {
    return !(i==SAW && w.has(SAW_P)) && !(i==CUFF && w.has(CUFF_D | REC_D));
}
inline Actions legal(const World &w) {
    Actions out;
    out.add(SELF); out.add(OTHER);
    for (int i: player_order) if (count(w.mine,i) && permitted(w,i)) out.add(OWN+i);
    if (count(w.mine,AD))
        for (int i=1;i<SLOTS;++i) if (count(w.theirs,i) && permitted(w,i)) out.add(TAKE+i);
    return out;
}
} // namespace bs
