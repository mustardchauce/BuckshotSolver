from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..core import (
    ADRENALINE, BEER, BLANK, BURNER_PHONE, CIGARETTE, EXPIRED_MEDICINE,
    HANDCUFFS, HANDSAW, INVERTER, ITEM_POOL, ITEM_VALUE, LIVE, MAGNIFIER,
    OPPONENT, SELF, enumerate_sequences,
)
from .context import TacticalContext

ItemBag = Tuple[Tuple[str, int], ...]
Beliefs = Tuple[Tuple[int, ...], ...]

# Sentinel for "this object has no such attribute", so a fast-path comparison cannot turn an
# unknown keyword into an exception that replace() did not raise before.
_UNSET = object()


def bag_from_dict(d: Dict[str, int]) -> ItemBag:
    return tuple(sorted((str(k), int(v)) for k, v in d.items() if int(v) > 0))


def bag_to_dict(bag: ItemBag) -> Dict[str, int]:
    return {k: int(v) for k, v in bag if int(v) > 0}


def bag_count(bag: ItemBag, item: str) -> int:
    for k, v in bag:
        if k == item:
            return int(v)
    return 0


def bag_change(bag: ItemBag, item: str, delta: int) -> ItemBag:
    """Add ``delta`` copies of ``item`` to a sorted ItemBag.

    An ItemBag is a sorted tuple of at most nine (name, count) pairs, so this is one linear pass.
    The previous version went bag -> dict -> mutate -> re-sort into a new tuple, and measured
    4.2 M calls / 7.8 s tottime / 57.9 s cumulative on a single 20,000-node search
    (tests/_profile_now_base.txt) -- one of the largest single costs in that run.
    """
    found = False
    out = []
    for name, count in bag:
        if name == item:
            found = True
            count += delta
            if count > 0:
                out.append((name, count))
        else:
            out.append((name, count))
    if not found:
        if delta <= 0:
            return bag
        out.append((item, int(delta)))
        out.sort()
    return tuple(out)


def normalize_beliefs(seqs: Iterable[Sequence[int]]) -> Beliefs:
    # Shell values are already integer LIVE/BLANK constants throughout the engine
    # (JSON observations also deserialize them as ints).  ``tuple(existing_tuple)``
    # is free, so avoid re-casting every shell on this extremely hot path.
    rows = [seq if isinstance(seq, tuple) else tuple(seq) for seq in seqs]
    if not rows:
        return tuple()
    if len(rows) == 1:
        return (rows[0],)
    return tuple(sorted(set(rows)))


def _deterministic_known_from_probs(ctx: TacticalContext) -> Dict[int, int]:
    known = {int(k): int(v) for k, v in (ctx.observation.get("known_shells") or {}).items()}
    probs = list(ctx.observation.get("future_live_probabilities") or [])
    for pos, p in enumerate(probs):
        if p <= 1e-12:
            known.setdefault(pos, BLANK)
        elif p >= 1.0 - 1e-12:
            known.setdefault(pos, LIVE)
    return known


@dataclass(frozen=True)
class ComboState:
    hp: int
    max_hp: int
    dealer_hp: int
    dealer_max_hp: int
    my_items: ItemBag
    dealer_items: ItemBag
    self_cuffed: bool
    dealer_cuffed: bool
    self_sawed: bool
    dealer_sawed: bool
    beliefs: Beliefs
    stage: int
    group: int
    load: int = 1
    player_turn: bool = True
    stage_won: bool = False
    player_dead: bool = False
    load_boundary: bool = False
    dealer_recovering: bool = False
    self_recovering: bool = False

    @staticmethod
    def from_context(ctx: TacticalContext) -> "ComboState":
        # Prefer the simulator's explicit public-belief support.  It is derived only
        # from information available to the actor and, unlike physical live/blank
        # counters, remains correct after an unknown Inverter changes the true count.
        raw_public = ctx.observation.get("public_belief_sequences") or []
        seqs = normalize_beliefs(raw_public) if raw_public else tuple()
        if not seqs:
            known = _deterministic_known_from_probs(ctx)
            # Backward-compatible fallback for old replays/observations whose ammo
            # counts are still exact integers.
            live = int(round(ctx.live))
            blank = int(round(ctx.blank))
            seqs = enumerate_sequences(live, blank, known)
            if not seqs:
                seqs = enumerate_sequences(live, blank, {})
        return ComboState(
            hp=ctx.hp,
            max_hp=ctx.max_hp,
            dealer_hp=ctx.dealer_hp,
            dealer_max_hp=ctx.dealer_max_hp,
            my_items=bag_from_dict(ctx.self_items),
            dealer_items=bag_from_dict(ctx.dealer_items),
            self_cuffed=ctx.self_cuffed,
            dealer_cuffed=ctx.dealer_cuffed,
            self_sawed=ctx.sawed_active,
            dealer_sawed=bool(ctx.observation.get("opponent_sawed_active")),
            beliefs=normalize_beliefs(seqs),
            stage=ctx.stage,
            group=ctx.group,
            load=ctx.load,
        )

    @property
    def shells(self) -> int:
        # Read 597 k times in a 4-position profile (tests/_profile_now_post_collapse.txt). The
        # answer is a pure function of ``beliefs``, and every transition rebuilds the state
        # through replace(), which drops this cache, so it cannot go stale.
        cached = self.__dict__.get("_shells")
        if cached is None:
            beliefs = self.beliefs
            cached = len(beliefs[0]) if beliefs else 0
            object.__setattr__(self, "_shells", cached)
        return cached

    @property
    def live(self) -> int:
        # NOT memoised, deliberately. Caching it (and p_live / the two item counts below) looked
        # free and measured 91% "hit rate" on 2.26 M calls, but it changes what every rebuilt state
        # carries in its __dict__, and on the hardest recorded position that cost ~650 MB of
        # working set (1473 MB vs 816 MB) while producing the SAME node count and the same depth.
        # See tests/probe_rss_one_hard.py --props on/off.
        return sum(1 for x in self.beliefs[0] if x == LIVE) if self.beliefs else 0

    @property
    def my_item_count(self) -> int:
        return sum(c for _, c in self.my_items)

    @property
    def dealer_item_count(self) -> int:
        return sum(c for _, c in self.dealer_items)

    @property
    def blank(self) -> int:
        return self.shells - self.live

    @property
    def p_live(self) -> float:
        if not self.beliefs or not self.beliefs[0]:
            return 0.0
        return sum(1 for seq in self.beliefs if seq[0] == LIVE) / len(self.beliefs)

    @property
    def known_current(self) -> Optional[int]:
        if not self.beliefs or not self.beliefs[0]:
            return None
        vals = {seq[0] for seq in self.beliefs}
        return next(iter(vals)) if len(vals) == 1 else None

    @property
    def preserve_items_after_stage(self) -> bool:
        return self.stage == 3

    def replace(self, **changes) -> "ComboState":
        # No no-op fast path here on purpose: measured on the replay corpus, most ComboState
        # updates do change a field, so the extra per-call comparison cost more than the
        # construction it occasionally skipped (6321ms -> 6605ms on the mid public case).
        # DealerMemory.replace keeps its fast path because most of its calls really are no-ops.
        #
        # A shallow __dict__ copy is faster here than a long chain of per-field
        # ``changes.get`` calls because ComboState has many fields but typical
        # transitions alter only one or two.
        #
        # Construction goes through object.__new__ and a direct __dict__ update rather than
        # ComboState(**d): with 21 fields the keyword-argument call is one of the largest
        # costs in a public-mode search. There is no __post_init__ and __dict__ holds every
        # field, so this is equivalent; updating __dict__ directly also bypasses the frozen
        # __setattr__ that a field-by-field write would hit.
        d = self.__dict__.copy()
        # The memoised hash covers every field, so it always goes. `_shells` is a pure function of
        # `beliefs` alone, so it only has to go when those change -- keeping it otherwise is what
        # lets the shell count survive a rebuild that touched, say, one HP value.
        d.pop("_hc", None)
        if "beliefs" in changes:
            d.pop("_shells", None)
        d.update(changes)
        clone = object.__new__(ComboState)
        clone.__dict__.update(d)
        return clone


def _combo_state_hash(self) -> int:
    """The dataclass hash, memoised on the instance.

    The generated __hash__ rebuilds a 20-tuple and hashes every field on every call. In the
    post-collapse profile ``hash`` + ``__hash__`` together were 6.7% of a 14 s run over 734 k
    calls, and the same state object is hashed repeatedly: once as a canonical() dict key, again
    when its frozenset is hashed, again on each memo/exact probe.

    Safe because ComboState is immutable and EVERY rebuild goes through replace(), which drops
    the cache. A stale hash would make equal objects hash differently -- strictly worse than not
    caching -- so the pop in replace() is load-bearing, not tidiness.
    """
    cached = self.__dict__.get("_hc")
    if cached is None:
        cached = hash((self.hp, self.max_hp, self.dealer_hp, self.dealer_max_hp, self.my_items,
                       self.dealer_items, self.self_cuffed, self.dealer_cuffed, self.self_sawed,
                       self.dealer_sawed, self.beliefs, self.stage, self.group, self.load,
                       self.player_turn, self.stage_won, self.player_dead, self.load_boundary,
                       self.dealer_recovering, self.self_recovering))
        object.__setattr__(self, "_hc", cached)
    return cached


ComboState.__hash__ = _combo_state_hash



@dataclass(frozen=True)
class Transition:
    probability: float
    state: ComboState
    observation: str = ""


def action_key(action: dict) -> tuple:
    return (action.get("type"), action.get("target"), action.get("item"), action.get("steal"))


def action_label(action: dict) -> str:
    if action.get("type") == "SHOOT":
        return f"SHOOT_{action.get('target')}"
    if action.get("item") == ADRENALINE and action.get("steal"):
        return f"ADRENALINE->{action.get('steal')}"
    return str(action.get("item"))


def _action(type_: str, target=None, item=None, steal=None) -> dict:
    return {"type": type_, "target": target, "item": item, "steal": steal}


def legal_player_actions(state: ComboState) -> List[dict]:
    if not state.player_turn or state.stage_won or state.player_dead or state.load_boundary or state.shells <= 0:
        return []
    out = [_action("SHOOT", target=SELF), _action("SHOOT", target=OPPONENT)]
    items = bag_to_dict(state.my_items)
    if items.get(BEER): out.append(_action("USE_ITEM", item=BEER))
    if items.get(CIGARETTE): out.append(_action("USE_ITEM", item=CIGARETTE))
    if items.get(HANDSAW) and not state.self_sawed: out.append(_action("USE_ITEM", item=HANDSAW))
    if items.get(HANDCUFFS) and not state.dealer_cuffed and not state.dealer_recovering: out.append(_action("USE_ITEM", item=HANDCUFFS))
    if items.get(MAGNIFIER): out.append(_action("USE_ITEM", item=MAGNIFIER))
    if items.get(BURNER_PHONE): out.append(_action("USE_ITEM", item=BURNER_PHONE))
    if items.get(EXPIRED_MEDICINE): out.append(_action("USE_ITEM", item=EXPIRED_MEDICINE))
    if items.get(INVERTER): out.append(_action("USE_ITEM", item=INVERTER))
    if items.get(ADRENALINE):
        out.append(_action("USE_ITEM", item=ADRENALINE)) # The visible steal window can expire.
        for steal, count in state.dealer_items:
            if count <= 0 or steal == ADRENALINE:
                continue
            if steal == HANDCUFFS and (state.dealer_cuffed or state.dealer_recovering):
                continue
            if steal == HANDSAW and state.self_sawed:
                continue
            out.append(_action("USE_ITEM", item=ADRENALINE, steal=steal))
    return out


@lru_cache(maxsize=32768)
def _filter_current(beliefs: Beliefs, shell: int) -> Beliefs:
    # ``beliefs`` is already canonical, so filtering preserves order/uniqueness.
    return tuple(seq for seq in beliefs if seq and seq[0] == shell)


@lru_cache(maxsize=32768)
def _pop_current(beliefs: Beliefs, shell: int) -> Beliefs:
    # Distinct full sequences can collapse after removing the current shell only if
    # they differed at that current shell; the shell filter prevents that, so no
    # set/sort normalization is required here.
    return tuple(seq[1:] for seq in beliefs if len(seq)>1 and seq[0] == shell)


def _branch_current(state: ComboState):
    if state.shells <= 0:
        return []
    out = []
    total = len(state.beliefs)
    for shell in (LIVE, BLANK):
        filt = _filter_current(state.beliefs, shell)
        if filt:
            out.append((len(filt) / total, shell, filt))
    return out


def _begin_player_turn(state: ComboState) -> ComboState:
    if state.self_cuffed:
        return state.replace(self_cuffed=False,self_recovering=True,player_turn=False)
    return state.replace(player_turn=True,self_recovering=False)

def _pass_player_turn(state: ComboState) -> ComboState:
    if state.dealer_cuffed:
        return _begin_player_turn(state.replace(dealer_cuffed=False, dealer_recovering=True))
    return state.replace(player_turn=False, dealer_recovering=False)


def load_boundary(state: ComboState, beliefs: Beliefs = None) -> ComboState:
    """Enter the reload boundary, which clears BOTH parties' handcuffs.

    Game source: RoundManager.EndTurn() takes its empty-chamber branch ("SHOTGUN IS EMPTY.
    NEXT ROUND") before either side's cuff check and calls StartRound(), whose first act is
    ``handcuffs.RemoveAllCuffsRoutine()`` under the comment "UNCUFF BOTH PARTIES BEFORE ITEM
    DISTRIBUTION". The same StartRound() call ends DealerChoice() when the sequence is empty
    and the beer handler when the final shell is ejected, so every reload removes both cuffs.

    Carrying them across the boundary instead made the leaf heuristic pay +5 for a cuff the
    game is about to delete. Recorded consequence: with one blank shell left, the dealer on
    1 HP with no items and the player holding only expired medicine and handcuffs, the solver
    spent the handcuffs (score 34.2) over simply shooting (31.4) purely on that phantom bonus.
    """
    if beliefs is not None:
        state = state.replace(beliefs=beliefs)
    return state.replace(load_boundary=True, player_turn=True, self_cuffed=False,
        self_recovering=False, dealer_cuffed=False, dealer_recovering=False)


def _after_pop_base(state: ComboState, new_beliefs: Beliefs) -> ComboState:
    if not new_beliefs or len(new_beliefs[0]) == 0:
        return load_boundary(state, new_beliefs)
    return state.replace(beliefs=new_beliefs)


def _apply_effective_item(state: ComboState, item: str) -> List[Transition]:
    if item == CIGARETTE:
        return [Transition(1.0, state.replace(hp=min(state.max_hp, state.hp + 1)), "heal")]
    if item == HANDSAW:
        return [Transition(1.0, state.replace(self_sawed=True), "saw armed")]
    if item == HANDCUFFS:
        return [Transition(1.0, state.replace(dealer_cuffed=True), "dealer cuffed")]
    if item == MAGNIFIER:
        out = []
        for p, shell, filt in _branch_current(state):
            out.append(Transition(p, state.replace(beliefs=filt), f"magnifier={shell}"))
        return out or [Transition(1.0, state, "magnifier no-op")]
    if item == INVERTER:
        if state.shells <= 0:
            return [Transition(1.0, state, "inverter no-op")]
        # Inverter flips the current shell but does NOT reveal what was flipped.
        # Transform every public-belief world and keep them in one information set.
        # Information is gained only later when a shot/beer/magnifier/etc. observes
        # an outcome.  Previous revisions incorrectly split by resulting live-count
        # signature, effectively telling the player the hidden pre-flip shell.
        flipped = normalize_beliefs(
            ((BLANK if seq[0] == LIVE else LIVE),) + tuple(seq[1:])
            for seq in state.beliefs if seq
        )
        return [Transition(1.0, state.replace(beliefs=flipped), "inverter flipped current (unobserved)")]
    if item == BEER:
        out = []
        for p, shell, _filt in _branch_current(state):
            nb = _pop_current(state.beliefs, shell)
            ns = _after_pop_base(state, nb)
            out.append(Transition(p, ns, f"beer ejected={shell}"))
        return out
    if item == BURNER_PHONE:
        n = state.shells
        if n <= 1:
            return [Transition(1.0, state, "phone no target")]
        total_b = len(state.beliefs)
        out = []
        # Steam v2.2.0.6 BurnerPhone.SendDialogue shifts index 7 back to 6.
        # Iterating raw indices preserves the doubled probability of position 6.
        for raw_pos in range(1, n):
            pos = raw_pos - 1 if raw_pos in (7, 8) else raw_pos
            for shell in (LIVE, BLANK):
                filt = normalize_beliefs(seq for seq in state.beliefs if seq[pos] == shell)
                if not filt:
                    continue
                p = (1.0 / (n - 1)) * (len(filt) / total_b)
                out.append(Transition(p, state.replace(beliefs=filt), f"phone[{pos}]={shell}"))
        return out or [Transition(1.0, state, "phone no-op")]
    if item == EXPIRED_MEDICINE:
        good = state.replace(hp=min(state.max_hp, state.hp + 2))
        bad_hp = state.hp - 1
        bad = state.replace(hp=max(0, bad_hp), player_dead=(bad_hp <= 0), player_turn=(bad_hp > 0))
        return [Transition(0.5, good, "medicine success"), Transition(0.5, bad, "medicine fail")]
    return [Transition(1.0, state, f"unsupported {item}")]


def apply_player_action(state: ComboState, action: dict) -> List[Transition]:
    if action.get("type") == "USE_ITEM":
        item = action.get("item")
        steal = action.get("steal")
        if item == ADRENALINE:
            if not steal and bag_count(state.my_items, ADRENALINE)>0:
                return [Transition(1.0,state.replace(my_items=bag_change(state.my_items,ADRENALINE,-1)),"adrenaline timeout")]
            if not steal or bag_count(state.my_items, ADRENALINE) <= 0 or bag_count(state.dealer_items, steal) <= 0:
                return []
            base = state.replace(
                my_items=bag_change(state.my_items, ADRENALINE, -1),
                dealer_items=bag_change(state.dealer_items, steal, -1),
            )
            return _apply_effective_item(base, steal)
        if not item or bag_count(state.my_items, item) <= 0:
            return []
        base = state.replace(my_items=bag_change(state.my_items, item, -1))
        return _apply_effective_item(base, item)

    if action.get("type") != "SHOOT":
        return []
    target = action.get("target")
    if target not in (SELF, OPPONENT):
        return []
    out: List[Transition] = []
    for p, shell, _filt in _branch_current(state):
        nb = _pop_current(state.beliefs, shell)
        ns = state.replace(beliefs=nb, self_sawed=False)
        had_saw = state.self_sawed
        if shell == LIVE:
            dmg = 2 if had_saw else 1
            if target == SELF:
                hp = state.hp - dmg
                ns = ns.replace(hp=max(0, hp), player_dead=(hp <= 0), player_turn=False)
                if hp > 0:
                    ns = _pass_player_turn(ns)
            else:
                dhp = state.dealer_hp - dmg
                if dhp <= 0:
                    ns = ns.replace(dealer_hp=0, stage_won=True, player_turn=False)
                else:
                    ns = ns.replace(dealer_hp=dhp)
                    ns = _pass_player_turn(ns)
        else:
            if target == SELF:
                ns = _begin_player_turn(ns)
            else:
                ns = _pass_player_turn(ns)
        if not ns.stage_won and not ns.player_dead and not nb:
            # EndTurn checks the empty chamber BEFORE either side's cuff check, and the
            # StartRound() it then calls uncuffs both parties.
            ns = load_boundary(ns)
        out.append(Transition(p, ns, f"shot {target} shell={shell}"))
    return out


def inventory_value(bag: ItemBag) -> float:
    return sum(ITEM_VALUE.get(item, 0.0) * count for item, count in bag)


def state_summary(state: ComboState) -> dict:
    return {
        "hp": state.hp,
        "dealer_hp": state.dealer_hp,
        "live": state.live,
        "blank": state.blank,
        "p_live": round(state.p_live, 4),
        "known_current": state.known_current,
        "my_items": bag_to_dict(state.my_items),
        "dealer_items": bag_to_dict(state.dealer_items),
        "dealer_cuffed": state.dealer_cuffed,
        "self_sawed": state.self_sawed,
        "player_turn": state.player_turn,
    }
