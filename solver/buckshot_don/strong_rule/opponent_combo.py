from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import permutations
from math import factorial
import hashlib
import random
import heapq
from typing import Dict, List, Optional, Tuple

from ..core import (
    ADRENALINE, BEER, BLANK, BURNER_PHONE, CIGARETTE, EXPIRED_MEDICINE,
    HANDCUFFS, HANDSAW, INVERTER, ITEM_VALUE, LIVE, MAGNIFIER, OPPONENT, SELF,
)
from .planning import (
    Beliefs, ComboState, ItemBag, Transition, bag_change, bag_count, bag_to_dict,
    inventory_value, normalize_beliefs, _filter_current, _pop_current, _UNSET, load_boundary,
)

# Bounded memo for _known_current. The key is four small ints plus a hashable frozen
# DealerMemory, so 100 k entries is a few tens of MB at worst, and the table is cleared rather
# than grown when it fills.
_KNOWN_CURRENT_CACHE: Dict[tuple, Optional[int]] = {}
_KNOWN_CURRENT_MAX = 100000
_KNOWN_MISS = object()

# Bounded memos for the two memory projections and for replace() itself. Each is a pure function
# of frozen, hashable arguments, so remembering a result cannot change an answer -- it only
# avoids rebuilding a dataclass that already exists. Measured on a 70-world / 8-shell / 16-item
# position (tests/profile_hard.py + tests/probe_state_churn.py):
#   _with_known_position   264 k calls, 3.41 s cumulative (13 us each)
#   DealerMemory.replace  1.66 M calls, 45% of them exact repeats of an earlier (memory, changes)
_SHIFT_CACHE: Dict[DealerMemory, DealerMemory] = {}
_KNOWN_POS_CACHE: Dict[tuple, DealerMemory] = {}
# Caps chosen by MEMORY, not by hit rate: measured, 200 k entries added ~250 MB to a hard-position
# run (1.03 GB -> 1.29 GB), which would take the live service from ~670 MB to ~900 MB. 50 k keeps
# the recent-revisit pattern (which is what these projections are) and costs a few tens of MB;
# both tables are CLEARED rather than evicted when they fill, so the footprint is hard-capped.
_KNOWN_POS_MAX = 50000
_MEMORY_REPLACE_CACHE: Dict[tuple, DealerMemory] = {}
_MEMORY_REPLACE_MAX = 50000
# Memos for the two expansion primitives. Their results are lists of (p, state, memory, label)
# that callers only iterate, and the signature is fully hashable, so a repeat is free.
_USE_ITEM_CACHE: Dict[tuple, list] = {}
_SHOOT_CACHE: Dict[tuple, list] = {}
_USE_ITEM_MAX = 30000


@dataclass(frozen=True)
class DealerMemory:
    known_shell: Optional[int] = None
    target: Optional[str] = None
    using_medicine: bool = False
    using_handsaw: bool = False
    ordered: bool = False
    dealer_order: Tuple[str, ...] = tuple()
    player_order: Tuple[str, ...] = tuple()
    # Mirror PlayerState.known_shells from the real simulator.  Burner Phone
    # knowledge is positional and survives a shot; positions shift left whenever
    # the current shell is popped.  This is private dealer information, not public.
    known_positions: Tuple[Tuple[int, int], ...] = tuple()
    previous_scan_cigs: Optional[bool] = None
    previous_scan_cigs_count: Optional[int] = None

    def replace(self, **changes) -> "DealerMemory":
        # Fast path first: most updates here are projections that often change nothing (for
        # example clearing an already empty order). Returning self skips the ten-field
        # reconstruction and preserves identity, which set/dict lookups short-circuit on.
        for key, value in changes.items():
            if getattr(self, key, _UNSET) != value:
                break
        else:
            return self
        # Second: the same (memory, changes) pair recurs constantly inside one dealer turn --
        # measured 45% of 1.66 M calls -- and the object it produces is frozen and equal, so the
        # earlier one can simply be shared.
        memo_key = (self, tuple(sorted(changes.items())))
        hit = _MEMORY_REPLACE_CACHE.get(memo_key)
        if hit is not None:
            return hit
        # __dict__ clone instead of a ten-keyword constructor. This function was the single
        # largest tottime entry in the post-collapse profile (231 k calls, 1.68 s of 14 s = 12%),
        # and most of that was the frozen dataclass __init__ running object.__setattr__ per field.
        d = self.__dict__.copy()
        d.pop("_hc", None)          # memoised hash of the OLD values; see _dealer_memory_hash
        d.update(changes)
        clone = object.__new__(DealerMemory)
        clone.__dict__.update(d)
        if len(_MEMORY_REPLACE_CACHE) >= _MEMORY_REPLACE_MAX:
            _MEMORY_REPLACE_CACHE.clear()
        _MEMORY_REPLACE_CACHE[memo_key] = clone
        return clone


def _dealer_memory_hash(self) -> int:
    """The dataclass hash, memoised on the instance; replace() drops it on every rebuild.

    Under the default 'uniform' order model every world of a group shares ONE DealerMemory object,
    so the same object is hashed once per world per canonical() call. Measured cost of hashing
    the pair (state, memory) on a 70-world position: ~2050 ns, of which the memory alone was
    ~640 ns; a cached hash is ~50 ns.
    """
    cached = self.__dict__.get("_hc")
    if cached is None:
        cached = hash((self.known_shell, self.target, self.using_medicine, self.using_handsaw,
                       self.ordered, self.dealer_order, self.player_order, self.known_positions,
                       self.previous_scan_cigs, self.previous_scan_cigs_count))
        object.__setattr__(self, "_hc", cached)
    return cached


DealerMemory.__hash__ = _dealer_memory_hash


@dataclass(frozen=True)
class DealerOutcome:
    probability: float
    state: ComboState
    sequence: Tuple[str, ...]
    damage_to_player: int
    player_killed: bool


@dataclass(frozen=True)
class DealerControlEndpoint:
    probability: float
    state: ComboState
    memory: DealerMemory
    damage_to_player: int
    actions: int


@dataclass(frozen=True)
class DealerPrivateHypothesis:
    probability: float
    beliefs: Beliefs
    memory: DealerMemory


@dataclass(frozen=True)
class DealerComboForecast:
    lethal_probability: float
    expected_damage: float
    expected_actions: float
    worst_damage: int
    damage_distribution: Tuple[Tuple[int, float], ...]
    probability_any_damage: float
    probability_two_plus_damage: float
    probability_control_returns: float
    probability_load_boundary: float
    probability_unresolved: float
    calculation_mode: str
    retained_probability_mass: float
    top_sequences: Tuple[Tuple[float, Tuple[str, ...], int, bool], ...]
    risk_score: float


@dataclass(frozen=True)
class _ControlStats:
    lethal: float
    expected_damage: float
    expected_actions: float
    damage_distribution: Tuple[Tuple[int, float], ...]
    control_returns: float
    load_boundary: float
    unresolved: float


class OriginalDealerComboPredictor:
    """Public-information multi-action predictor for OriginalDealerAgent.

    The real dealer's internal item order and private Burner Phone information are
    not visible to a PublicAgent. This predictor therefore branches over possible
    first-action choices implied by an unknown item order, then recursively follows
    the original dealer's item-use rules until the turn actually returns to PLAYER,
    a load boundary is reached, or the player dies.

    Crucially, Adrenaline is treated as an *enabler* exactly like the original port:
    when the dealer owns Adrenaline, player items are appended to its scan and can
    become the effective item later in the same combo after Magnifier/Beer/etc.
    """

    def __init__(
        self,
        max_actions: int = 12,
        max_outcomes: int = 96,
        exact_complexity_limit: int = 2500,
    ):
        self.max_actions = max(1, int(max_actions))
        self.max_outcomes = max(8, int(max_outcomes))
        # Exact memoized DP is surprisingly cheap for the small/medium tactical
        # chambers humans normally reason about (2-6 shells, a handful of items).
        # Only factorial hidden-order states beyond this budget fall back to a beam.
        self.exact_complexity_limit = max(1000, int(exact_complexity_limit))

    @staticmethod
    def _known_positions_dict(memory: DealerMemory) -> Dict[int, int]:
        return {int(pos): int(shell) for pos, shell in memory.known_positions}

    @staticmethod
    def _with_known_position(memory: DealerMemory, pos: int, shell: int) -> DealerMemory:
        """Add one known shell to the dealer's private knowledge, memoised.

        Pure function of (memory, pos, shell) -- all three are hashable frozen values -- and it
        was 264 k calls / 3.41 s cumulative in a 45-second profile of a hard position (13 us
        each, almost all of it rebuilding and re-sorting the known-position tuple). The same
        (memory, pos, shell) triple recurs constantly inside one dealer turn.
        """
        key = (memory, int(pos), int(shell))
        hit = _KNOWN_POS_CACHE.get(key)
        if hit is not None:
            return hit
        known = OriginalDealerComboPredictor._known_positions_dict(memory)
        known[int(pos)] = int(shell)
        out = memory.replace(known_positions=tuple(sorted(known.items())))
        if len(_KNOWN_POS_CACHE) >= _KNOWN_POS_MAX:
            # Clear rather than evict one: the entries share memory objects with the search's own
            # caches, so a hard cap keeps a long-running service from growing without bound.
            _KNOWN_POS_CACHE.clear()
        _KNOWN_POS_CACHE[key] = out
        return out

    @staticmethod
    def _shift_known_positions(memory: DealerMemory) -> DealerMemory:
        """Move every known position one shell to the left after a shot; memoised, same reason."""
        hit = _SHIFT_CACHE.get(memory)
        if hit is not None:
            return hit
        shifted = tuple(sorted(
            (int(pos) - 1, int(shell))
            for pos, shell in memory.known_positions
            if int(pos) > 0
        ))
        out = memory.replace(known_positions=shifted)
        if len(_SHIFT_CACHE) >= _KNOWN_POS_MAX:
            _SHIFT_CACHE.clear()
        _SHIFT_CACHE[memory] = out
        return out

    @staticmethod
    def _known_current(state: ComboState, memory: DealerMemory) -> Optional[int]:
        """Which shell the dealer privately knows, or None.

        Wrapped in a bounded memo: it is a pure function of the integer counts plus the memory
        (it never reads the belief support), it was 94 k calls / 0.68 s cumulative in the
        post-collapse profile, and the same (counts, memory) signature recurs constantly.
        The cache is module-level but hard-capped, so a long-running service cannot grow it.
        """
        key = (state.live, state.blank, state.shells, state.group, memory)
        hit = _KNOWN_CURRENT_CACHE.get(key, _KNOWN_MISS)
        if hit is not _KNOWN_MISS:
            return hit
        value = OriginalDealerComboPredictor._known_current_uncached(state, memory)
        if len(_KNOWN_CURRENT_CACHE) >= _KNOWN_CURRENT_MAX:
            _KNOWN_CURRENT_CACHE.clear()
        _KNOWN_CURRENT_CACHE[key] = value
        return value

    @staticmethod
    def _known_current_uncached(state: ComboState, memory: DealerMemory) -> Optional[int]:
        # Transient DealerIntelligence knowledge (Magnifier/Inverter target) wins.
        if memory.known_shell is not None:
            return memory.known_shell

        # group=0 marks the main campaign: FigureOutShell is Endless-only.
        if state.group == 0 and state.shells > 1:
            return None

        known = OriginalDealerComboPredictor._known_positions_dict(memory)
        if 0 in known:
            return int(known[0])

        # Endless FigureOutShell(): the original dealer combines its remembered
        # phone/magnifier slots with the *physical* remaining live/blank counts.
        # _split_count_signatures() ensures each exact branch has fixed counts.
        known_live = sum(1 for pos, shell in known.items() if 0 <= pos < state.shells and shell == LIVE)
        known_blank = sum(1 for pos, shell in known.items() if 0 <= pos < state.shells and shell == BLANK)
        unknown_live = state.live - known_live
        unknown_blank = state.blank - known_blank
        if unknown_live == 0:
            return BLANK
        if unknown_blank == 0:
            return LIVE

        # The original dealer knows the final physical shell even without an item.
        # For n>1 it does *not* perform arbitrary posterior reasoning over belief
        # sequences; it only uses known slots + remaining counts (FigureOutShell).
        if state.shells == 1:
            if state.live == 1:
                return LIVE
            if state.blank == 1:
                return BLANK
        return None

    @staticmethod
    def _prepare_memory(state: ComboState, memory: DealerMemory) -> DealerMemory:
        """Mirror BeginDealerTurn + FigureOutShell/last-shell targeting."""
        if memory.known_shell is not None:
            return memory
        known = OriginalDealerComboPredictor._known_current(state, memory)
        if known is None:
            return memory
        return replace(
            memory,
            known_shell=int(known),
            target=OPPONENT if int(known) == LIVE else SELF,
        )

    @staticmethod
    def _coin_player_probability(state: ComboState) -> float:
        if state.group == 0:
            return 0.5
        # Original Endless CoinFlip(): live>blank => player, blank>live => self,
        # tie => 50/50. ComboState branches always have a fixed count signature.
        if state.live > state.blank:
            return 1.0
        if state.live < state.blank:
            return 0.0
        return 0.5

    @staticmethod
    def _branch_current(state: ComboState):
        total = len(state.beliefs)
        if total <= 0 or state.shells <= 0:
            return []
        out = []
        for shell in (LIVE, BLANK):
            seqs = _filter_current(state.beliefs, shell)
            if seqs:
                out.append((len(seqs) / total, shell, seqs))
        return out

    @staticmethod
    def _pop(beliefs: Beliefs, shell: int) -> Beliefs:
        return _pop_current(beliefs, shell)

    @staticmethod
    @staticmethod
    def knowledge_gate(state: ComboState, memory: DealerMemory) -> bool:
        """True when an item is blocked ONLY by what the dealer knows, and another held item can
        change that knowledge.

        Why this exists (交接说明 15.4): _action_cases draws the next item proportionally to the
        item counts among the currently actionable items. For a single scan that IS the exact
        average over uniformly random inventory orders. The drift comes from the re-scan after
        each use, where the game keeps the skipped items at the head of the order. Measured on a
        battery (tests/dealer_policy_diff.py): with a magnifier->inverter pair in hand the model
        under-prices the dealer's two-damage turn by 5.2x on average, and in four cases it never
        plays the line at all (1.00 real against 0.000).

        The exact scan model costs 2-10x (dealer_skip_model='front'), so it is only worth paying
        for where the two can disagree -- which is exactly a knowledge-dependent item sitting next
        to a knowledge-changing one:
            blocked on knowledge : inverter (wants a known blank), handsaw (known live),
                                   beer (anything but a known live)
            changes knowledge    : magnifier (reveals the current shell), phone (can complete the
                                   elimination rule), cigarettes (raise hp off 1 for the medicine)
        Everywhere else the count marginal has nothing to drift on.
        """
        items = bag_to_dict(state.dealer_items)
        known = OriginalDealerComboPredictor._known_current(state, memory)
        n = state.shells
        changes_knowledge = ((items.get(MAGNIFIER, 0) > 0 and known is None and n != 1)
            or (items.get(BURNER_PHONE, 0) > 0 and n > 2))
        if not changes_knowledge:
            return False
        if items.get(INVERTER, 0) > 0 and known != BLANK: return True
        if items.get(HANDSAW, 0) > 0 and known != LIVE: return True
        if items.get(BEER, 0) > 0 and known == LIVE: return True
        # Cigarettes can lift the dealer off 1 hp, which is what makes the medicine usable.
        if (items.get(CIGARETTE, 0) > 0 and items.get(EXPIRED_MEDICINE, 0) > 0
                and state.dealer_hp == 1): return True
        return False

    @staticmethod
    def _item_actionable(state: ComboState, memory: DealerMemory, item: str) -> bool:
        known = OriginalDealerComboPredictor._known_current(state, memory)
        n = state.shells
        if item == MAGNIFIER:
            return known is None and n != 1
        if item == CIGARETTE:
            return state.dealer_hp < state.dealer_max_hp
        if item == EXPIRED_MEDICINE:
            # Same tests in the same order as before, but the cigarette hold is read straight off
            # the bag instead of building a dict of the whole inventory first (bag_to_dict was
            # 125 k calls / 0.23 s tottime in the post-collapse profile, and this was its caller).
            if (state.dealer_hp >= state.dealer_max_hp or memory.using_medicine
                    or state.dealer_hp == 1):
                return False
            held = memory.previous_scan_cigs
            if held is None:
                held = bag_count(state.dealer_items, CIGARETTE) > 0
            return not held
        if item == BEER:
            return known != LIVE and n != 1
        if item == HANDCUFFS:
            return (not state.self_cuffed) and (not state.self_recovering) and n != 1
        if item == HANDSAW:
            return (not state.dealer_sawed) and known == LIVE
        if item == BURNER_PHONE:
            return n > 2
        if item == INVERTER:
            return known == BLANK
        return False

    @staticmethod
    def _remove_first(order: Tuple[str, ...], item: str) -> Tuple[str, ...]:
        xs = list(order)
        try:
            xs.remove(item)
        except ValueError:
            return order
        return tuple(xs)

    @staticmethod
    @lru_cache(maxsize=512)
    def _orders_for_bag(bag: ItemBag) -> Tuple[Tuple[str, ...], ...]:
        xs = []
        for item, count in bag:
            xs.extend([item] * int(count))
        if not xs:
            return (tuple(),)
        return tuple(sorted(set(permutations(xs))))

    @staticmethod
    def _order_count(bag: ItemBag) -> int:
        n = sum(int(c) for _i, c in bag)
        if n <= 1:
            return 1
        den = 1
        for _item, count in bag:
            den *= factorial(int(count))
        return factorial(n) // den

    def _ordered_action_cases(self, state: ComboState, memory: DealerMemory) -> List[Tuple[float, str, Optional[str]]]:
        using_adrenaline = ADRENALINE in memory.dealer_order
        for item in memory.dealer_order:
            if item == ADRENALINE:
                continue
            if self._item_actionable(state, memory, item):
                return [(1.0, item, "own")]
        if using_adrenaline:
            for item in memory.player_order:
                if item == ADRENALINE:
                    continue
                if self._item_actionable(state, memory, item):
                    return [(1.0, item, "steal")]

        saw_available = HANDSAW in memory.dealer_order
        saw_stealable = using_adrenaline and HANDSAW in memory.player_order
        known = self._known_current(state, memory)
        if not memory.using_handsaw and not state.dealer_sawed and known != BLANK and (saw_available or saw_stealable):
            p_player = self._coin_player_probability(state)
            out = []
            if p_player > 0:
                out.append((p_player, HANDSAW, "own" if saw_available else "steal"))
            if p_player < 1:
                out.append((1.0 - p_player, "SHOOT", SELF))
            return out

        if memory.target in (SELF, OPPONENT):
            return [(1.0, "SHOOT", memory.target)]
        p_player = self._coin_player_probability(state)
        out = []
        if p_player > 0:
            out.append((p_player, "SHOOT", OPPONENT))
        if p_player < 1:
            out.append((1.0 - p_player, "SHOOT", SELF))
        return out

    def _action_cases(self, state: ComboState, memory: DealerMemory) -> List[Tuple[float, str, Optional[str]]]:
        """Return (probability, effective_item_or_SHOOT, source).

        source is "own", "steal", or the shoot target. Unknown inventory ordering is
        approximated exactly at the *first actionable category* level: all dealer-owned
        actionable copies precede appended player items; if none are actionable, an
        Adrenaline-enabled steal is selected among actionable player-item copies.
        """
        if memory.ordered:
            return self._ordered_action_cases(state, memory)

        own_valid = []
        total = 0
        for item, count in state.dealer_items:
            if item == ADRENALINE or count <= 0:
                continue
            if self._item_actionable(state, memory, item):
                own_valid.append((item, count))
                total += count
        if total > 0:
            return [(count / total, item, "own") for item, count in own_valid]

        if bag_count(state.dealer_items, ADRENALINE) > 0:
            steal_valid = []
            total_steal = 0
            for item, count in state.my_items:
                if item == ADRENALINE or count <= 0:
                    continue
                if item == HANDCUFFS and (state.self_cuffed or state.self_recovering):
                    continue
                if self._item_actionable(state, memory, item):
                    steal_valid.append((item, count))
                    total_steal += count
            if total_steal > 0:
                return [(count / total_steal, item, "steal") for item, count in steal_valid]

        # Blind-handsaw branch runs after the main scan and may steal player saw.
        return self._blind_tail_cases(state, memory)

    def _use_item(self, state: ComboState, memory: DealerMemory, item: str, source: str):
        """Memoised front for _use_item_uncached.

        The body is a PURE function of (state, memory, item, source) -- it reads no instance
        configuration, and every helper it calls is static -- and it was 201 k calls / 14.9 s
        cumulative in a 48-second profile of a hard position (74 us each). The same triple recurs
        across nodes because transpositions are common, and callers only ever iterate the returned
        list, so sharing one result is safe.
        """
        key = (state, memory, item, source)
        hit = _USE_ITEM_CACHE.get(key)
        if hit is not None:
            return hit
        out = self._use_item_uncached(state, memory, item, source)
        if len(_USE_ITEM_CACHE) >= _USE_ITEM_MAX:
            _USE_ITEM_CACHE.clear()
        _USE_ITEM_CACHE[key] = out
        return out

    def _use_item_uncached(self, state: ComboState, memory: DealerMemory, item: str, source: str):
        scan = list(memory.dealer_order)
        if ADRENALINE in scan: scan += list(memory.player_order)
        if not memory.ordered:
            scan = [i for i,c in state.dealer_items for _ in range(c)]
            if ADRENALINE in scan: scan += [i for i,c in state.my_items for _ in range(c)]
        if item in scan: scan.remove(item)
        memory = memory.replace(previous_scan_cigs=CIGARETTE in scan,previous_scan_cigs_count=scan.count(CIGARETTE))
        dorder = memory.dealer_order
        porder = memory.player_order
        if source == "steal":
            base = state.replace(
                dealer_items=bag_change(state.dealer_items, ADRENALINE, -1),
                my_items=bag_change(state.my_items, item, -1),
            )
            label = f"ADRENALINE->{item}"
            if memory.ordered:
                dorder = self._remove_first(dorder, ADRENALINE)
                porder = self._remove_first(porder, item)
        else:
            base = state.replace(dealer_items=bag_change(state.dealer_items, item, -1))
            label = item
            if memory.ordered:
                dorder = self._remove_first(dorder, item)

        memory = memory.replace(dealer_order=dorder, player_order=porder)

        if item == CIGARETTE:
            return [(1.0, base.replace(dealer_hp=min(base.dealer_max_hp, base.dealer_hp + 1)), memory, label)]
        if item == HANDCUFFS:
            return [(1.0, base.replace(self_cuffed=True), memory, label)]
        if item == HANDSAW:
            mem = memory.replace(target=OPPONENT, using_handsaw=True)
            return [(1.0, base.replace(dealer_sawed=True), mem, label)]
        if item == MAGNIFIER:
            out = []
            for p, shell, seqs in self._branch_current(base):
                target = OPPONENT if shell == LIVE else SELF
                mem = memory.replace(known_shell=shell, target=target)
                mem = self._with_known_position(mem, 0, shell)
                out.append((p, base.replace(beliefs=seqs), mem, f"{label}[{shell}]") )
            return out
        if item == INVERTER:
            # Original uses inverter only on a known blank and then targets player.
            transformed = normalize_beliefs(
                ((LIVE if seq[0] == BLANK else BLANK),) + tuple(seq[1:])
                for seq in base.beliefs if seq
            )
            mem = memory.replace(known_shell=LIVE, target=OPPONENT)
            mem = self._with_known_position(mem, 0, LIVE)
            return [(1.0, base.replace(beliefs=transformed), mem, label)]
        if item == BEER:
            out = []
            for p, shell, _seqs in self._branch_current(base):
                nb = self._pop(base.beliefs, shell)
                ns = base.replace(beliefs=nb)
                if not nb:
                    ns = load_boundary(ns)
                # Endless quirk: transient knownShell clears, but dealerTarget is
                # retained. Persistent positional knowledge shifts after the pop.
                mem = self._shift_known_positions(memory)
                if state.group != 0: mem = mem.replace(known_shell=None)
                out.append((p, ns, mem, f"{label}[{shell}]"))
            return out
        if item == BURNER_PHONE:
            # Phone information is private. Branch by revealed (position,shell), then
            # condition the dealer's physical belief subset; no public leak is assumed.
            n = base.shells
            if n <= 1:
                return [(1.0, base, memory, label)]
            total_b = len(base.beliefs)
            out = []
            for pos in range(1, n):
                for shell in (LIVE, BLANK):
                    filt = normalize_beliefs(seq for seq in base.beliefs if seq[pos] == shell)
                    if not filt:
                        continue
                    p = (1.0 / (n - 1)) * len(filt) / total_b
                    mem = self._with_known_position(memory, pos, shell)
                    out.append((p, base.replace(beliefs=filt), mem, f"{label}[{pos}={shell}]"))
            return out or [(1.0, base, memory, label)]
        if item == EXPIRED_MEDICINE:
            good = base.replace(dealer_hp=min(base.dealer_max_hp, base.dealer_hp + 2))
            bad_hp = base.dealer_hp - 1
            bad = base.replace(dealer_hp=max(0, bad_hp))
            mem = memory.replace(using_medicine=True)
            return [(0.5, good, mem, f"{label}[success]"), (0.5, bad, mem, f"{label}[fail]")]
        return [(1.0, base, memory, label)]

    def _shoot(self, state: ComboState, memory: DealerMemory, target: str):
        """Memoised front for _shoot_uncached; same argument as _use_item above."""
        key = (state, memory, target)
        hit = _SHOOT_CACHE.get(key)
        if hit is not None:
            return hit
        out = self._shoot_uncached(state, memory, target)
        if len(_SHOOT_CACHE) >= _USE_ITEM_MAX:
            _SHOOT_CACHE.clear()
        _SHOOT_CACHE[key] = out
        return out

    def _shoot_uncached(self, state: ComboState, memory: DealerMemory, target: str):
        out = []
        for p, shell, _seqs in self._branch_current(state):
            nb = self._pop(state.beliefs, shell)
            ns = state.replace(beliefs=nb, dealer_sawed=False)
            dmg_to_player = 0
            if shell == LIVE:
                dmg = 2 if state.dealer_sawed else 1
                if target == OPPONENT:
                    hp = state.hp - dmg
                    dmg_to_player = min(state.hp, dmg)
                    ns = ns.replace(hp=max(0, hp), player_dead=(hp <= 0))
                else:
                    ns = ns.replace(dealer_hp=max(0, state.dealer_hp - dmg))
            # Every shot increments the simulator turn token, resetting dealer's
            # transient intelligence memory even when it immediately acts again.
            #
            # NOTE (verified by experiment, 交接说明 15.6): carrying known_shell/target across the
            # shots of one turn looks right from DealerIntelligence.gd -- they are member
            # variables and BeginDealerTurn() resets only mainLoopFinished/usingHandsaw/
            # usingMedicine -- and it does move the synthetic battery slightly closer to the
            # oracle (0.234 -> 0.250 against 0.250). But it moves the hand-checked audit table
            # away from the recorded game (tests_probabilities death 0.3333 -> 0.1667 and
            # runtime/analyze_last.py 0%/58.33%/41.67% -> 55.6%/30.6%/13.9%). Recorded evidence
            # beats a source-reading inference, so the reset stays until someone can show which
            # game code path clears it.
            shifted_mem = self._shift_known_positions(memory)
            next_mem = DealerMemory(
                ordered=memory.ordered,
                dealer_order=memory.dealer_order,
                player_order=memory.player_order,
                known_positions=shifted_mem.known_positions,


                previous_scan_cigs_count=memory.dealer_order.count(CIGARETTE)+(memory.player_order.count(CIGARETTE) if ADRENALINE in memory.dealer_order else 0) if memory.ordered else bag_count(state.dealer_items,CIGARETTE)+(bag_count(state.my_items,CIGARETTE) if bag_count(state.dealer_items,ADRENALINE)>0 else 0),
                previous_scan_cigs=(CIGARETTE in memory.dealer_order or (ADRENALINE in memory.dealer_order and CIGARETTE in memory.player_order)) if memory.ordered else (bag_count(state.dealer_items,CIGARETTE)>0 or (bag_count(state.dealer_items,ADRENALINE)>0 and bag_count(state.my_items,CIGARETTE)>0)),
            )
            if ns.player_dead:
                ns = ns.replace(player_turn=False)
            elif ns.dealer_hp <= 0:
                # Terminal takes priority over a reload or skipped player turn.
                # The folded recursion must not allow a zero-HP dealer to act again.
                ns = ns.replace(stage_won=True, player_turn=False)
            elif not nb:
                ns = load_boundary(ns)
            elif target == SELF and shell == BLANK:
                ns = ns.replace(player_turn=False)  # dealer keeps the turn
            else:
                if state.self_cuffed:
                    ns = ns.replace(self_cuffed=False, self_recovering=True, player_turn=False)
                else:
                    ns = ns.replace(player_turn=True, self_recovering=False)
            out.append((p, ns, next_mem, f"SHOOT_{target}[{shell}]", dmg_to_player))
        return out

    @staticmethod
    def _split_count_signatures(state: ComboState):
        """Branch a mixed public belief into physical count signatures.

        OriginalDealer's Endless CoinFlip uses the *real* live/blank counters.
        After an unknown Inverter the player may be uncertain about those counters,
        so the predictor must average over the possible signatures rather than using
        an arbitrary first belief sequence.
        """
        if not state.beliefs:
            return [(1.0, state)]
        groups = {}
        for seq in state.beliefs:
            live = sum(1 for x in seq if x == LIVE)
            groups.setdefault((live, len(seq) - live), []).append(seq)
        total = len(state.beliefs)
        return [
            (len(seqs) / total, state.replace(beliefs=normalize_beliefs(seqs)))
            for _sig, seqs in sorted(groups.items())
        ]

    def _beam_outcomes(self, state: ComboState) -> List[DealerOutcome]:
        frontier = [
            (p, sub, DealerMemory(), tuple(), 0)
            for p, sub in self._split_count_signatures(state)
        ]
        finished: List[DealerOutcome] = []
        for _layer in range(self.max_actions):
            if not frontier:
                break
            nxt_frontier = []
            for path_prob, cur, memory, seq, damage in frontier:
                if cur.player_dead or cur.player_turn or cur.load_boundary or cur.shells <= 0:
                    finished.append(DealerOutcome(path_prob, cur, seq, damage, cur.player_dead))
                    continue
                memory = self._prepare_memory(cur, memory)
                for p_action, item_or_shoot, source in self._action_cases(cur, memory):
                    if item_or_shoot == "SHOOT":
                        for p, ns, nmem, label, dmg in self._shoot(cur, memory, str(source)):
                            nxt_frontier.append((path_prob * p_action * p, ns, nmem, seq + (label,), damage + dmg))
                    else:
                        for p, ns, nmem, label in self._use_item(cur, memory, item_or_shoot, str(source)):
                            nxt_frontier.append((path_prob * p_action * p, ns, nmem, seq + (label,), damage))
            if not nxt_frontier:
                frontier = []
                break
            # Bounded beam: retain high-probability and high-consequence branches.
            key_fn = lambda row: (
                row[1].player_dead,
                row[4],
                row[0],
                len(row[3]),
            )
            if len(nxt_frontier) > self.max_outcomes:
                frontier = heapq.nlargest(self.max_outcomes, nxt_frontier, key=key_fn)
            else:
                frontier = sorted(nxt_frontier, key=key_fn, reverse=True)
        for path_prob, cur, _memory, seq, damage in frontier:
            finished.append(DealerOutcome(path_prob, cur, seq, damage, cur.player_dead))
        return finished[: self.max_outcomes] if len(finished) > self.max_outcomes else finished

    def quick_risk(self, state: ComboState) -> float:
        """Cheap combo-aware leaf approximation.

        Full control-window probabilities are computed for profiled root candidates.
        Doing that at every internal DP leaf is unnecessarily expensive, so this
        approximation is used only for search ordering/value propagation.
        """
        if state.player_turn or state.stage_won or state.player_dead or state.load_boundary or state.shells <= 0:
            return 0.0

        # If public belief spans several physical live-count signatures (possible
        # after unknown Inverter), average the cheap risk across those worlds.
        split = self._split_count_signatures(state)
        if len(split) > 1:
            return sum(p * self.quick_risk(sub) for p, sub in split)

        d = bag_to_dict(state.dealer_items)
        mine = bag_to_dict(state.my_items)
        known = state.known_current
        p_live = state.p_live
        adrenaline = d.get(ADRENALINE, 0) > 0
        saw_access = d.get(HANDSAW, 0) > 0 or (adrenaline and mine.get(HANDSAW, 0) > 0)
        cuffs_access = d.get(HANDCUFFS, 0) > 0 or (adrenaline and mine.get(HANDCUFFS, 0) > 0)
        inverter_access = d.get(INVERTER, 0) > 0 or (adrenaline and mine.get(INVERTER, 0) > 0)
        magnifier_access = d.get(MAGNIFIER, 0) > 0 or (adrenaline and mine.get(MAGNIFIER, 0) > 0)
        phone_access = d.get(BURNER_PHONE, 0) > 0 or (adrenaline and mine.get(BURNER_PHONE, 0) > 0)
        info_access = known is not None or state.shells == 1 or magnifier_access

        if known == LIVE:
            attack_prob = 1.0
        elif known == BLANK:
            attack_prob = 1.0 if inverter_access else 0.0
        elif info_access:
            attack_prob = p_live + (1.0 - p_live) * (1.0 if inverter_access else 0.0)
        else:
            attack_prob = self._coin_player_probability(state)

        hit_damage = 2 if saw_access else 1
        lethal = attack_prob if state.hp <= hit_damage else 0.0

        # Multi-hit control-window approximation: handcuffs plus at least two live
        # shells and information can chain ordinary one-damage hits before control
        # returns.  Exact probability is computed by forecast() for root candidates.
        multi_hit = 0.0
        if state.hp >= 2 and hit_damage == 1 and cuffs_access and state.live >= 2:
            info_strength = 0.95 if magnifier_access else (0.78 if phone_access else 0.45)
            live_density = state.live / max(1, state.shells)
            multi_hit = min(1.0, attack_prob * info_strength * (0.55 + 0.75 * live_density))
            if state.hp <= 2:
                lethal = max(lethal, multi_hit)

        risk = 1150.0 * lethal + 125.0 * attack_prob * hit_damage + 150.0 * multi_hit
        if cuffs_access:
            risk += 80.0
        if magnifier_access and saw_access:
            risk += 85.0
        if magnifier_access and adrenaline and mine.get(HANDSAW, 0) > 0:
            risk += 120.0
        if d.get(BEER, 0) and not info_access:
            risk += 18.0
        return risk

    @staticmethod
    def _merge_endpoints(rows: List[DealerControlEndpoint]) -> Tuple[DealerControlEndpoint, ...]:
        merged: Dict[Tuple[ComboState, DealerMemory, int, int], float] = {}
        for row in rows:
            if row.probability <= 1e-15:
                continue
            key = (row.state, row.memory, int(row.damage_to_player), int(row.actions))
            merged[key] = merged.get(key, 0.0) + float(row.probability)
        return tuple(
            DealerControlEndpoint(prob, state, memory, dmg, actions)
            for (state, memory, dmg, actions), prob in merged.items()
        )

    @lru_cache(maxsize=2048)
    def _control_endpoints_cached(
        self,
        state: ComboState,
        memory: DealerMemory,
        remaining: int,
    ) -> Tuple[DealerControlEndpoint, ...]:
        """Exact endpoint distribution while DEALER owns the control window.

        Unlike ``_control_stats`` this preserves dealer private memory and the fixed
        hidden inventory order at the next observable boundary.  It is used by the
        online Bayesian tracker, not by the ordinary fast leaf heuristic.
        """
        if state.stage_won or state.dealer_hp <= 0 or state.player_dead or state.player_turn or state.load_boundary or state.shells <= 0 or remaining <= 0:
            return (DealerControlEndpoint(1.0, state, memory, 0, 0),)

        memory = self._prepare_memory(state, memory)
        out: List[DealerControlEndpoint] = []
        for p_action, item_or_shoot, source in self._action_cases(state, memory):
            if item_or_shoot == "SHOOT":
                branches = [
                    (p, ns, nmem, dmg)
                    for p, ns, nmem, _label, dmg in self._shoot(state, memory, str(source))
                ]
            else:
                branches = [
                    (p, ns, nmem, 0)
                    for p, ns, nmem, _label in self._use_item(state, memory, item_or_shoot, str(source))
                ]
            for p_branch, ns, nmem, immediate_damage in branches:
                w = float(p_action) * float(p_branch)
                if w <= 1e-15:
                    continue
                for child in self._control_endpoints_cached(ns, nmem, remaining - 1):
                    out.append(DealerControlEndpoint(
                        w * child.probability,
                        child.state,
                        child.memory,
                        int(immediate_damage) + child.damage_to_player,
                        1 + child.actions,
                    ))
        if not out:
            return (DealerControlEndpoint(1.0, state, memory, 0, 0),)
        return self._merge_endpoints(out)

    def control_endpoints(
        self,
        state: ComboState,
        memory: DealerMemory,
        *,
        remaining: Optional[int] = None,
    ) -> Tuple[DealerControlEndpoint, ...]:
        """Return exact dealer-control endpoints from one hidden-memory hypothesis."""
        return self._control_endpoints_cached(state, memory, self.max_actions if remaining is None else int(remaining))

    # ------------------------------------------------------------------ skip-aware scan
    #
    # The unordered model re-derives "which item is used next" from the item COUNTS at every
    # step. That is exact for the first scan, but not afterwards: the real dealer scans its list
    # from the head and, after every use, restarts from the head -- so the items it skipped are
    # STILL IN FRONT (DealerIntelligence.gd:123-151). Re-drawing uniformly forgets that, and with
    # duplicate items the drift is large: measured up to 0.69 total variation against exact
    # enumeration on a real position, and 0.00 whenever the inventory has no duplicate.
    #
    # This tracks the scan order explicitly for the duration of one turn:
    #   * own_front / steal_front -- concrete items KNOWN to be in front, in order, and
    #   * the rest of each block -- a uniformly random arrangement (the prior).
    # It costs no extra search worlds: the knowledge is carried INSIDE the turn recursion, which
    # the folded dealer turn (search.dealer_turn_model='folded') already provides. With the
    # step expansion the knowledge cannot survive between nodes, because the dealer's memory is
    # private and therefore not part of the public information set.
    #
    # Nothing here is a mean-field average: for a uniformly random arrangement of a multiset, the
    # probability that the items before the first usable one are exactly a given multiset P is
    #     arrangements(P) * arrangements_starting_usable(rest - P) / arrangements(all)
    # and within P every concrete order is equally likely. Both are closed forms, so the exact
    # distribution is affordable -- unlike enumerating all orderings, which costs ~50 ms here.

    @staticmethod
    def _bag_minus(bag: ItemBag, front: Tuple[str, ...]) -> ItemBag:
        """``bag`` with every item of the concrete ``front`` removed once."""
        remaining = {item: int(count) for item, count in bag}
        for item in front:
            remaining[item] = remaining.get(item, 0) - 1
            if remaining[item] <= 0:
                remaining.pop(item, None)
        return tuple(sorted(remaining.items()))

    @staticmethod
    def _arrangements(bag: ItemBag) -> int:
        return OriginalDealerComboPredictor._order_count(bag)

    @staticmethod
    def _sub_multisets(bag: ItemBag, limit: int = 32) -> Optional[List[ItemBag]]:
        """Every sub-multiset of ``bag`` (sorted tuples), or ``None`` past ``limit`` entries.

        ``None`` means "too many to enumerate", which the callers turn into a count-based fallback;
        an empty list would instead mean "no sub-multisets", i.e. silently skip a block.
        """
        out: List[ItemBag] = [tuple()]
        for item, count in bag:
            grown = []
            for base in out:
                counts = dict(base)
                for take in range(1, int(count) + 1):
                    grown.append(tuple(sorted({**counts, item: take}.items())))
            out = out + grown
            if len(out) > limit:
                return None
        return out

    @staticmethod
    def _front_items(front: Tuple[ItemBag, ...]) -> Tuple[str, ...]:
        """Every item of a front, in scan order (used to remove them from the block)."""
        return tuple(item for segment in front for item, count in segment for _ in range(count))

    def _prune_prefixes(
        self,
        rows: List[Tuple[float, ItemBag]],
        cap: Optional[int],
    ) -> List[Tuple[float, ItemBag]]:
        """Keep the ``cap`` heaviest prefixes and renormalise; ``None`` keeps every one.

        Every possible front is a separate recursion state that cannot be merged with the others,
        so the number of prefixes is what makes the exact model expensive. The weight is strongly
        concentrated, so keeping only the heaviest few is the cheapest way to trade a little
        accuracy for a lot of time -- and how much of each is measurable
        (tests/verify_front_scan_model.py).
        """
        if cap is None or len(rows) <= cap:
            return rows
        rows = sorted(rows, key=lambda row: -row[0])[:cap]
        total = sum(p for p, _bag in rows)
        if total <= 0:
            return rows
        return [(p / total, bag) for p, bag in rows]

    def _segment_scan_cases(
        self,
        segment: ItemBag,
        state: ComboState,
        memory: DealerMemory,
        cap: Optional[int] = None,
    ) -> List[Tuple[float, str, ItemBag, ItemBag]]:
        """``[(probability, used_item, skipped_prefix, tail)]`` inside one uniform segment.

        A segment is a multiset whose internal order is uniformly random -- exactly what is known
        about items that were skipped: that they are ahead of the rest, and nothing about their
        relative order. So instead of materialising that multiset's permutations (what the first
        version of this did, and where most of its cost went) the closed form is applied directly:
        the used item is the first usable item of a uniform arrangement, and everything before it
        is again a multiset with a uniform order.
        """
        usable = {item: int(count) for item, count in segment
                  if int(count) > 0 and self._item_actionable(state, memory, item)}
        if not usable:
            return []
        non_usable = tuple(sorted((item, int(count)) for item, count in segment if item not in usable))
        prefixes = self._sub_multisets(non_usable)
        if prefixes is None:
            return []
        total = self._arrangements(segment)
        if total <= 0:
            return []
        weights: List[Tuple[float, ItemBag]] = []
        for prefix in prefixes:
            rest = self._bag_minus(segment, tuple(i for i, c in prefix for _ in range(c)))
            starts = sum(self._arrangements(self._bag_minus(rest, (item,)))
                         for item, count in rest if count > 0 and item in usable)
            if starts <= 0:
                continue
            weights.append((self._arrangements(prefix) * starts / total, prefix))
        out: List[Tuple[float, str, ItemBag, ItemBag]] = []
        for p_prefix, prefix in self._prune_prefixes(weights, cap):
            rest = self._bag_minus(segment, tuple(i for i, c in prefix for _ in range(c)))
            starts = sum(self._arrangements(self._bag_minus(rest, (item,)))
                         for item, count in rest if count > 0 and item in usable)
            if starts <= 0:
                continue
            for item, count in rest:
                if count <= 0 or item not in usable:
                    continue
                tail = self._bag_minus(rest, (item,))
                out.append((p_prefix * self._arrangements(tail) / starts, item, prefix, tail))
        return out

    def _front_cases(
        self,
        front: Tuple[ItemBag, ...],
        state: ComboState,
        memory: DealerMemory,
        cap: Optional[int] = None,
    ) -> List[Tuple[float, str, Tuple[ItemBag, ...]]]:
        """First usable item across an ordered list of uniform segments, with the new front."""
        segments = [s for s in front if s]
        for index, segment in enumerate(segments):
            cases = self._segment_scan_cases(segment, state, memory, cap)
            if cases:
                before = tuple(segments[:index])
                after = tuple(segments[index + 1:])
                return [(p, item,
                         before + ((prefix,) if prefix else ()) + ((tail,) if tail else ()) + after)
                        for p, item, prefix, tail in cases]
        return []

    def _uniform_scan_branches(
        self,
        bag: ItemBag,
        state: ComboState,
        memory: DealerMemory,
        cap: Optional[int] = None,
    ) -> Optional[List[Tuple[float, str, ItemBag, ItemBag]]]:
        """Branches for the first usable item of a uniformly random arrangement of ``bag``.

        Returns ``[]`` when nothing in ``bag`` is usable (the caller moves to the next block) and
        ``None`` when the closed form would need an unreasonable enumeration -- the caller then
        falls back to the count marginal for that block. Returning ``[]`` there would silently
        skip a whole block.
        """
        usable = {item: int(count) for item, count in bag
                  if int(count) > 0 and self._item_actionable(state, memory, item)}
        if not usable:
            return []
        non_usable = tuple(sorted((item, int(count)) for item, count in bag if item not in usable))
        prefixes = self._sub_multisets(non_usable)
        if prefixes is None:
            return None
        total = self._arrangements(bag)
        if total <= 0:
            return None
        weights: List[Tuple[float, ItemBag]] = []
        for prefix in prefixes:
            rest = self._bag_minus(bag, tuple(i for i, c in prefix for _ in range(c)))
            starts = sum(self._arrangements(self._bag_minus(rest, (item,)))
                         for item, count in rest if count > 0 and item in usable)
            if starts <= 0:
                continue
            weights.append((self._arrangements(prefix) * starts / total, prefix))
        out: List[Tuple[float, str, ItemBag, ItemBag]] = []
        for p_prefix, prefix in self._prune_prefixes(weights, cap):
            rest = self._bag_minus(bag, tuple(i for i, c in prefix for _ in range(c)))
            starts = sum(self._arrangements(self._bag_minus(rest, (item,)))
                         for item, count in rest if count > 0 and item in usable)
            if starts <= 0:
                continue
            for item, count in rest:
                if count <= 0 or item not in usable:
                    continue
                tail = self._bag_minus(rest, (item,))
                out.append((p_prefix * self._arrangements(tail) / starts, item, prefix, tail))
        return out

    def _blind_tail_cases(self, state: ComboState, memory: DealerMemory) -> List[Tuple[float, str, Optional[str]]]:
        """The order-independent tail of the scan: blind handsaw, then shooting."""
        saw_available = bag_count(state.dealer_items, HANDSAW) > 0
        saw_stealable = bag_count(state.dealer_items, ADRENALINE) > 0 and bag_count(state.my_items, HANDSAW) > 0
        known = self._known_current(state, memory)
        if not memory.using_handsaw and not state.dealer_sawed and known != BLANK and (saw_available or saw_stealable):
            p_player = self._coin_player_probability(state)
            out = []
            if p_player > 0:
                out.append((p_player, HANDSAW, "own" if saw_available else "steal"))
            if p_player < 1:
                out.append((1.0 - p_player, "SHOOT", SELF))
            return out
        if memory.target in (SELF, OPPONENT):
            return [(1.0, "SHOOT", memory.target)]
        p_player = self._coin_player_probability(state)
        out = []
        if p_player > 0:
            out.append((p_player, "SHOOT", OPPONENT))
        if p_player < 1:
            out.append((1.0 - p_player, "SHOOT", SELF))
        return out

    def _scan_cases(
        self,
        state: ComboState,
        memory: DealerMemory,
        own_front: Tuple[ItemBag, ...],
        steal_front: Tuple[ItemBag, ...],
        cap: Optional[int] = None,
    ) -> List[Tuple[float, str, str, Tuple[ItemBag, ...], Tuple[ItemBag, ...]]]:
        """One scan of the dealer's list, returning the next knowledge state with each case.

        Scan order is the real one and it matters: the dealer's own block (known front, then its
        unknown remainder) is scanned to exhaustion BEFORE the Adrenaline-appended player block.
        """
        cases = self._front_cases(own_front, state, memory, cap)
        if cases:
            return [(p, item, "own", new_front, steal_front) for p, item, new_front in cases]
        rest = self._bag_minus(state.dealer_items, self._front_items(own_front))
        branches = self._uniform_scan_branches(rest, state, memory, cap)
        if branches is None:
            return [(p, item, "own", own_front, steal_front)
                    for p, item in self._counted_block_cases(state.dealer_items, state, memory)]
        if branches:
            return [(p, item, "own", own_front + ((prefix,) if prefix else ()) + (tail,), steal_front)
                    for p, item, prefix, tail in branches]
        if bag_count(state.dealer_items, ADRENALINE) > 0:
            cases = self._front_cases(steal_front, state, memory, cap)
            if cases:
                return [(p, item, "steal", own_front, new_front) for p, item, new_front in cases]
            rest = self._bag_minus(state.my_items, self._front_items(steal_front))
            branches = self._uniform_scan_branches(rest, state, memory, cap)
            if branches is None:
                return [(p, item, "steal", own_front, steal_front)
                        for p, item in self._counted_block_cases(state.my_items, state, memory)]
            if branches:
                return [(p, item, "steal", own_front,
                         steal_front + ((prefix,) if prefix else ()) + (tail,))
                        for p, item, prefix, tail in branches]
        return [(p, item, source, own_front, steal_front)
                for p, item, source in self._blind_tail_cases(state, memory)]

    def _counted_block_cases(self, bag: ItemBag, state: ComboState,
                             memory: DealerMemory) -> List[Tuple[float, str]]:
        """Count-based marginal over one block -- the live model's rule, used as a fallback."""
        valid = [(item, int(count)) for item, count in bag
                 if item != ADRENALINE and int(count) > 0 and self._item_actionable(state, memory, item)]
        total = sum(count for _item, count in valid)
        if total <= 0:
            return []
        return [(count / total, item) for item, count in valid]

    @lru_cache(maxsize=4096)
    def _front_turn_cached(
        self,
        state: ComboState,
        memory: DealerMemory,
        own_front: Tuple[ItemBag, ...],
        steal_front: Tuple[ItemBag, ...],
        remaining: int,
        cap: Optional[int] = None,
    ) -> Tuple[DealerControlEndpoint, ...]:
        """Endpoint distribution with the scan-order knowledge carried through the turn."""
        if state.stage_won or state.dealer_hp <= 0 or state.player_dead or state.player_turn or state.load_boundary or state.shells <= 0 or remaining <= 0:
            return (DealerControlEndpoint(1.0, state, memory, 0, 0),)
        memory = self._prepare_memory(state, memory)
        out: List[DealerControlEndpoint] = []
        for p_action, item, source, next_own, next_steal in self._scan_cases(
                state, memory, own_front, steal_front, cap):
            if item == "SHOOT":
                branches = [(p, ns, nmem, dmg)
                            for p, ns, nmem, _label, dmg in self._shoot(state, memory, str(source))]
            else:
                branches = [(p, ns, nmem, 0)
                            for p, ns, nmem, _label in self._use_item(state, memory, item, str(source))]
            for p_branch, ns, nmem, damage in branches:
                weight = float(p_action) * float(p_branch)
                if weight <= 1e-15:
                    continue
                for child in self._front_turn_cached(ns, nmem, next_own, next_steal, remaining - 1, cap):
                    out.append(DealerControlEndpoint(
                        weight * child.probability, child.state, child.memory,
                        int(damage) + child.damage_to_player, 1 + child.actions))
        if not out:
            return (DealerControlEndpoint(1.0, state, memory, 0, 0),)
        return self._merge_endpoints(out)

    def control_endpoints_front(
        self,
        state: ComboState,
        memory: DealerMemory,
        *,
        remaining: Optional[int] = None,
        cap: Optional[int] = None,
    ) -> Tuple[DealerControlEndpoint, ...]:
        """Like ``control_endpoints`` but exact about items skipped by the scan.

        ``cap`` keeps only that many front prefixes per scan (weight-pruned). ``None`` is exact.
        """
        return self._front_turn_cached(state, memory, tuple(), tuple(),
                                       self.max_actions if remaining is None else int(remaining),
                                       cap)

    # ------------------------------------------------------------------ gated (lazy) scan
    #
    # Exactness only costs anything at the scans where the skipped items MATTER. If nothing in
    # front is usable right now, the front is just a queue of unusable items: it delays the scan
    # but cannot change which item is used, and the count marginal over the remaining inventory is
    # then exact. The expensive case is the rare one where an item that was skipped earlier has
    # BECOME usable (a magnifier reveals a blank, so the Inverter in front is usable now).
    #
    # So this variant carries a plain multiset of "items passed over so far in this turn" -- one
    # deterministic segment, not a distribution over fronts -- runs the count marginal while that
    # set has nothing usable in it, and switches to the exact closed form for the scans where it
    # does have something usable. State count stays at the cheap model's level, and the extra work
    # is paid only on the scans that can actually be wrong.

    def _gated_scan_cases(
        self,
        state: ComboState,
        memory: DealerMemory,
        passed: ItemBag,
    ) -> List[Tuple[float, str, str, ItemBag]]:
        """``[(probability, item, source, next_passed)]`` for one scan of the gated model."""
        held_passed = self._bag_minus(passed, ())          # items passed over that are still held
        passed_usable = any(int(count) > 0 and self._item_actionable(state, memory, item)
                            for item, count in held_passed)
        if passed_usable:
            cases = self._segment_scan_cases(held_passed, state, memory)
            if cases:
                # The scan stops inside the front, so only the part skipped before the used item
                # stays in front. (Which part is uncertain; the used item's own branch is kept.)
                return [(p, item, "own", prefix) for p, item, prefix, _tail in cases]
        own = [(p, item, "own") for p, item in self._counted_block_cases(state.dealer_items, state, memory)]
        if own:
            return [(p, item, source, self._passed_after(state, memory, passed, item))
                    for p, item, source in own]
        if bag_count(state.dealer_items, ADRENALINE) > 0:
            steal = [(p, item, "steal") for p, item in self._counted_block_cases(state.my_items, state, memory)]
            if steal:
                return [(p, item, source, self._passed_after(state, memory, passed, item, state.my_items))
                        for p, item, source in steal]
        return [(p, item, source, passed) for p, item, source in self._blind_tail_cases(state, memory)]

    def _passed_after(self, state: ComboState, memory: DealerMemory, passed: ItemBag, used: str,
                      block: Optional[ItemBag] = None) -> ItemBag:
        """The passed set after using ``used``: everything that was not usable at this scan.

        Deterministic by construction (that is the point of the gated model): the union of what was
        already passed with what is unusable right now, minus the used item. Over-approximating is
        deliberate -- the alternative is carrying a whole distribution over fronts, which is the
        expensive exact model.
        """
        bag = {item: int(count) for item, count in passed}
        for item, count in (state.dealer_items if block is None else block):
            if int(count) > 0 and not self._item_actionable(state, memory, item):
                bag[item] = bag.get(item, 0) + int(count)
        bag[used] = bag.get(used, 0) - 1
        return tuple(sorted((item, count) for item, count in bag.items() if count > 0))

    @lru_cache(maxsize=8192)
    def _gated_turn_cached(
        self,
        state: ComboState,
        memory: DealerMemory,
        passed: ItemBag,
        remaining: int,
    ) -> Tuple[DealerControlEndpoint, ...]:
        if state.stage_won or state.dealer_hp <= 0 or state.player_dead or state.player_turn or state.load_boundary or state.shells <= 0 or remaining <= 0:
            return (DealerControlEndpoint(1.0, state, memory, 0, 0),)
        memory = self._prepare_memory(state, memory)
        out: List[DealerControlEndpoint] = []
        for p_action, item, source, next_passed in self._gated_scan_cases(state, memory, passed):
            if item == "SHOOT":
                branches = [(p, ns, nmem, dmg)
                            for p, ns, nmem, _label, dmg in self._shoot(state, memory, str(source))]
            else:
                branches = [(p, ns, nmem, 0)
                            for p, ns, nmem, _label in self._use_item(state, memory, item, str(source))]
            for p_branch, ns, nmem, damage in branches:
                weight = float(p_action) * float(p_branch)
                if weight <= 1e-15:
                    continue
                for child in self._gated_turn_cached(ns, nmem, next_passed, remaining - 1):
                    out.append(DealerControlEndpoint(
                        weight * child.probability, child.state, child.memory,
                        int(damage) + child.damage_to_player, 1 + child.actions))
        if not out:
            return (DealerControlEndpoint(1.0, state, memory, 0, 0),)
        return self._merge_endpoints(out)

    def control_endpoints_gated(
        self,
        state: ComboState,
        memory: DealerMemory,
        *,
        remaining: Optional[int] = None,
    ) -> Tuple[DealerControlEndpoint, ...]:
        """Cheap scan model: count marginal, exact only where a skipped item became usable."""
        return self._gated_turn_cached(state, memory, tuple(),
                                       self.max_actions if remaining is None else int(remaining))



    def control_endpoints_bounded(
        self,
        state: ComboState,
        memory: DealerMemory,
        *,
        remaining: int = 8,
        max_outcomes: int = 32,
    ) -> Tuple[Tuple[DealerControlEndpoint, ...], float]:
        """Probability beam that preserves fixed order and private memory.

        Returns ``(endpoints, retained_mass)``.  This is used only when the online
        posterior update is too large for exact recursion.
        """
        frontier = [(1.0, state, memory, 0, 0)]
        finished: List[DealerControlEndpoint] = []
        for _ in range(max(1, int(remaining))):
            if not frontier:
                break
            nxt = []
            for path_prob, cur, mem, damage, actions in frontier:
                if cur.stage_won or cur.dealer_hp <= 0 or cur.player_dead or cur.player_turn or cur.load_boundary or cur.shells <= 0:
                    finished.append(DealerControlEndpoint(path_prob, cur, mem, damage, actions))
                    continue
                mem = self._prepare_memory(cur, mem)
                for p_action, item_or_shoot, source in self._action_cases(cur, mem):
                    if item_or_shoot == "SHOOT":
                        branches = [
                            (p, ns, nmem, dmg)
                            for p, ns, nmem, _label, dmg in self._shoot(cur, mem, str(source))
                        ]
                    else:
                        branches = [
                            (p, ns, nmem, 0)
                            for p, ns, nmem, _label in self._use_item(cur, mem, item_or_shoot, str(source))
                        ]
                    for p_branch, ns, nmem, dmg in branches:
                        w = path_prob * p_action * p_branch
                        if w > 1e-15:
                            nxt.append((w, ns, nmem, damage + int(dmg), actions + 1))
            if not nxt:
                frontier = []
                break
            limit = max(4, int(max_outcomes))
            key_fn = lambda r: (r[1].player_dead, r[3], r[0])
            if len(nxt) > limit:
                frontier = heapq.nlargest(limit, nxt, key=key_fn)
            else:
                frontier = sorted(nxt, key=key_fn, reverse=True)
        finished.extend(DealerControlEndpoint(p, st, mem, dmg, act) for p, st, mem, dmg, act in frontier)
        merged = list(self._merge_endpoints(finished))
        merged.sort(key=lambda r: r.probability, reverse=True)
        merged = merged[: max(4, int(max_outcomes))]
        retained = sum(r.probability for r in merged)
        return tuple(merged), retained

    @staticmethod
    def _sample_order_from_bag(bag: ItemBag, rng: random.Random) -> Tuple[str, ...]:
        xs: List[str] = []
        for item, count in bag:
            xs.extend([item] * int(count))
        rng.shuffle(xs)
        return tuple(xs)

    def initial_private_hypotheses(
        self,
        state: ComboState,
        *,
        max_orders: int = 256,
    ) -> Tuple[DealerPrivateHypothesis, ...]:
        """Prior over hidden-but-fixed inventory ordering with no private shell memory.

        Small order spaces are enumerated exactly.  Large 8-slot inventories are
        sampled *without ever materializing the factorial permutation space*; this is
        essential when Adrenaline makes both dealer and player order relevant.
        """
        dcount = self._order_count(state.dealer_items)
        # Retain player order even before dealer acquires adrenaline on a reload.
        uses_adrenaline = True
        pcount = self._order_count(state.my_items) if uses_adrenaline else 1
        total = dcount * pcount
        limit = max(1, int(max_orders))
        if total <= limit:
            dorders = self._orders_for_bag(state.dealer_items)
            porders = self._orders_for_bag(state.my_items) if uses_adrenaline else (tuple(),)
            combos = [(d, p) for d in dorders for p in porders]
        else:
            payload = repr((state.dealer_items, state.my_items, state.shells, state.stage, state.group)).encode("utf-8")
            seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
            rng = random.Random(seed)
            combos = []
            seen = set()
            attempts = 0
            max_attempts = limit * 20
            while len(combos) < limit and attempts < max_attempts:
                attempts += 1
                d = self._sample_order_from_bag(state.dealer_items, rng)
                p = self._sample_order_from_bag(state.my_items, rng) if uses_adrenaline else tuple()
                key = (d, p)
                if key in seen:
                    continue
                seen.add(key)
                combos.append(key)
            if not combos:
                combos = [(self._sample_order_from_bag(state.dealer_items, rng), tuple())]
        w = 1.0 / max(1, len(combos))
        return tuple(
            DealerPrivateHypothesis(
                w, state.beliefs,
                DealerMemory(ordered=True, dealer_order=dorder, player_order=porder),
            )
            for dorder, porder in combos
        )

    def forecast_with_private_hypotheses(
        self,
        state: ComboState,
        hypotheses: Tuple[DealerPrivateHypothesis, ...],
    ) -> DealerComboForecast:
        """Forecast a dealer window from a posterior over private memory/order.

        Each hypothesis carries a hidden-world subset conditioned on what the dealer
        may privately know.  The public state supplies HP/items/cuffs; only the shell
        support and private memory are replaced per hypothesis.
        """
        if not hypotheses:
            return self.forecast(state)
        damage_mass: Dict[int, float] = {}
        lethal = expected_damage = expected_actions = 0.0
        control_returns = load_boundary = unresolved = 0.0
        total_w = 0.0
        for h in hypotheses:
            if h.probability <= 1e-15 or not h.beliefs:
                continue
            sub = state.replace(beliefs=h.beliefs)
            stats = self._control_stats(sub, h.memory, self.max_actions)
            w = float(h.probability)
            total_w += w
            lethal += w * stats.lethal
            expected_damage += w * stats.expected_damage
            expected_actions += w * stats.expected_actions
            control_returns += w * stats.control_returns
            load_boundary += w * stats.load_boundary
            unresolved += w * stats.unresolved
            for dmg, p in stats.damage_distribution:
                damage_mass[int(dmg)] = damage_mass.get(int(dmg), 0.0) + w * float(p)
        if total_w <= 1e-15:
            return self.forecast(state)
        damage_dist = tuple(sorted((d, p / total_w) for d, p in damage_mass.items())) or ((0, 1.0),)
        lethal /= total_w
        expected_damage /= total_w
        expected_actions /= total_w
        control_returns /= total_w
        load_boundary /= total_w
        unresolved /= total_w
        worst = max((d for d, p in damage_dist if p > 1e-15), default=0)
        any_damage = sum(p for d, p in damage_dist if d >= 1)
        two_plus = sum(p for d, p in damage_dist if d >= 2)
        risk = 1450.0 * lethal + 165.0 * expected_damage + 180.0 * two_plus + 6.0 * expected_actions + 80.0 * unresolved
        return DealerComboForecast(
            lethal, expected_damage, expected_actions, worst, damage_dist, any_damage,
            two_plus, control_returns, load_boundary, unresolved,
            "private_posterior_exact", 1.0, tuple(), risk,
        )

    @staticmethod
    def _shift_damage_distribution(dist: Tuple[Tuple[int, float], ...], add: int) -> Dict[int, float]:
        return {int(d) + int(add): float(p) for d, p in dist}

    @lru_cache(maxsize=50000)
    def _control_stats(self, state: ComboState, memory: DealerMemory, remaining: int) -> _ControlStats:
        if state.player_dead:
            return _ControlStats(1.0, 0.0, 0.0, ((0, 1.0),), 0.0, 0.0, 0.0)
        if state.stage_won or state.dealer_hp <= 0:
            return _ControlStats(0.0, 0.0, 0.0, ((0, 1.0),), 0.0, 0.0, 0.0)
        if state.player_turn:
            return _ControlStats(0.0, 0.0, 0.0, ((0, 1.0),), 1.0, 0.0, 0.0)
        if state.load_boundary or state.shells <= 0:
            return _ControlStats(0.0, 0.0, 0.0, ((0, 1.0),), 0.0, 1.0, 0.0)
        if remaining <= 0:
            return _ControlStats(0.0, 0.0, 0.0, ((0, 1.0),), 0.0, 0.0, 1.0)

        lethal = expected_damage = expected_actions = 0.0
        control_returns = load_boundary = unresolved = 0.0
        damage_mass: Dict[int, float] = {}

        memory = self._prepare_memory(state, memory)
        cases = self._action_cases(state, memory)
        for p_action, item_or_shoot, source in cases:
            if item_or_shoot == "SHOOT":
                branches = [
                    (p, ns, nmem, dmg)
                    for p, ns, nmem, _label, dmg in self._shoot(state, memory, str(source))
                ]
            else:
                branches = [
                    (p, ns, nmem, 0)
                    for p, ns, nmem, _label in self._use_item(state, memory, item_or_shoot, str(source))
                ]
            for p_branch, ns, nmem, immediate_damage in branches:
                w = p_action * p_branch
                if w <= 0.0:
                    continue
                child = self._control_stats(ns, nmem, remaining - 1)
                lethal += w * child.lethal
                expected_damage += w * (immediate_damage + child.expected_damage)
                expected_actions += w * (1.0 + child.expected_actions)
                control_returns += w * child.control_returns
                load_boundary += w * child.load_boundary
                unresolved += w * child.unresolved
                for d, p_d in child.damage_distribution:
                    key = int(d) + int(immediate_damage)
                    damage_mass[key] = damage_mass.get(key, 0.0) + w * p_d

        total = sum(damage_mass.values())
        if total <= 0.0:
            return _ControlStats(0.0, 0.0, 0.0, ((0, 1.0),), 0.0, 0.0, 1.0)
        # Numerical normalization only; action/observation branches are intended to
        # sum to one in the predictor model.
        damage_dist = tuple(sorted((d, p / total) for d, p in damage_mass.items()))
        return _ControlStats(
            lethal=min(1.0, lethal),
            expected_damage=expected_damage,
            expected_actions=expected_actions,
            damage_distribution=damage_dist,
            control_returns=min(1.0, control_returns),
            load_boundary=min(1.0, load_boundary),
            unresolved=min(1.0, unresolved),
        )

    def _exact_control_stats(self, state: ComboState) -> _ControlStats:
        # Branch mixed physical count signatures and hidden-but-fixed inventory
        # orders. This mirrors OriginalDealerAgent's persistent list scan instead of
        # re-randomizing the first actionable item after every action.
        parts = self._split_count_signatures(state)
        dealer_orders = self._orders_for_bag(state.dealer_items)
        if bag_count(state.dealer_items, ADRENALINE) > 0:
            player_orders = self._orders_for_bag(state.my_items)
        else:
            player_orders = (tuple(),)

        lethal = expected_damage = expected_actions = 0.0
        control_returns = load_boundary = unresolved = 0.0
        damage_mass: Dict[int, float] = {}
        order_weight = 1.0 / max(1, len(dealer_orders) * len(player_orders))
        for p_part, sub in parts:
            for dorder in dealer_orders:
                for porder in player_orders:
                    mem = DealerMemory(ordered=True, dealer_order=dorder, player_order=porder)
                    st = self._control_stats(sub, mem, self.max_actions)
                    w = p_part * order_weight
                    lethal += w * st.lethal
                    expected_damage += w * st.expected_damage
                    expected_actions += w * st.expected_actions
                    control_returns += w * st.control_returns
                    load_boundary += w * st.load_boundary
                    unresolved += w * st.unresolved
                    for d, p_d in st.damage_distribution:
                        damage_mass[d] = damage_mass.get(d, 0.0) + w * p_d
        return _ControlStats(
            lethal, expected_damage, expected_actions, tuple(sorted(damage_mass.items())),
            control_returns, load_boundary, unresolved
        )

    def _exact_complexity_score(self, state: ComboState) -> int:
        dealer_orders = self._order_count(state.dealer_items)
        adrenaline = bag_count(state.dealer_items, ADRENALINE) > 0
        player_orders = self._order_count(state.my_items) if adrenaline else 1
        return (
            max(1, len(state.beliefs))
            * max(1, state.shells)
            * max(1, dealer_orders)
            * max(1, player_orders)
        )

    @lru_cache(maxsize=12000)
    def forecast_fast(self, state: ComboState) -> DealerComboForecast:
        """Probability-only dealer forecast for inner search loops.

        This deliberately omits illustrative ``top_sequences``.  In exact-DP
        states the old :meth:`forecast` computed the exact probability statistics
        *and then ran a second bounded beam solely to populate those debug
        sequences*.  Risk profiling calls this function hundreds of times per
        decision, so paying for a second tree there dominated runtime without
        changing any score or action.

        The returned probability fields and risk score are identical to
        :meth:`forecast`; only ``top_sequences`` is empty.
        """
        if state.player_turn or state.stage_won or state.player_dead or state.load_boundary:
            return DealerComboForecast(
                0.0, 0.0, 0.0, 0, ((0, 1.0),), 0.0, 0.0, 1.0, 0.0, 0.0,
                "boundary", 1.0, tuple(), 0.0
            )

        complexity = self._exact_complexity_score(state)
        if complexity <= self.exact_complexity_limit:
            stats = self._exact_control_stats(state)
            damage_dist = stats.damage_distribution
            lethal = stats.lethal
            expected_damage = stats.expected_damage
            expected_actions = stats.expected_actions
            control_returns = stats.control_returns
            load_boundary = stats.load_boundary
            unresolved = stats.unresolved
            mode = "exact_dp"
            retained_mass = 1.0
        else:
            rows = self._beam_outcomes(state)
            retained_mass = sum(r.probability for r in rows)
            mass = retained_mass or 1.0
            lethal = sum(r.probability for r in rows if r.player_killed) / mass
            expected_damage = sum(r.probability * r.damage_to_player for r in rows) / mass
            expected_actions = sum(r.probability * len(r.sequence) for r in rows) / mass
            damage_mass: Dict[int, float] = {}
            for r in rows:
                damage_mass[r.damage_to_player] = damage_mass.get(r.damage_to_player, 0.0) + r.probability / mass
            damage_dist = tuple(sorted(damage_mass.items())) or ((0, 1.0),)
            control_returns = sum(
                r.probability for r in rows
                if r.state.player_turn and not r.state.player_dead and not r.state.load_boundary
            ) / mass
            load_boundary = sum(r.probability for r in rows if r.state.load_boundary and not r.player_killed) / mass
            unresolved = sum(
                r.probability for r in rows
                if not r.player_killed and not r.state.player_turn and not r.state.load_boundary and r.state.shells > 0
            ) / mass
            mode = "bounded_beam"

        worst = max((d for d, prob in damage_dist if prob > 1e-15), default=0)
        any_damage = sum(prob for d, prob in damage_dist if d >= 1)
        two_plus = sum(prob for d, prob in damage_dist if d >= 2)
        risk = (
            1450.0 * lethal
            + 165.0 * expected_damage
            + 180.0 * two_plus
            + 6.0 * expected_actions
            + 80.0 * unresolved
        )
        return DealerComboForecast(
            lethal, expected_damage, expected_actions, worst, damage_dist, any_damage,
            two_plus, control_returns, load_boundary, unresolved, mode, retained_mass,
            tuple(), risk
        )

    @lru_cache(maxsize=12000)
    def forecast(self, state: ComboState) -> DealerComboForecast:
        if state.player_turn or state.stage_won or state.player_dead or state.load_boundary:
            return DealerComboForecast(
                0.0, 0.0, 0.0, 0, ((0, 1.0),), 0.0, 0.0, 1.0, 0.0, 0.0,
                "boundary", 1.0, tuple(), 0.0
            )

        complexity = self._exact_complexity_score(state)
        use_exact = complexity <= self.exact_complexity_limit
        rows = None

        if use_exact:
            stats = self._exact_control_stats(state)
            damage_dist = stats.damage_distribution
            lethal = stats.lethal
            expected_damage = stats.expected_damage
            expected_actions = stats.expected_actions
            control_returns = stats.control_returns
            load_boundary = stats.load_boundary
            unresolved = stats.unresolved
            mode = "exact_dp"
            retained_mass = 1.0
        else:
            # Large 7-8-shell / many-item states can explode combinatorially.  Use the
            # bounded beam there; probability fields are approximate and the retained
            # mass is exposed so traces can tell how much of the model was kept.
            rows = self._beam_outcomes(state)
            retained_mass = sum(r.probability for r in rows)
            mass = retained_mass or 1.0
            lethal = sum(r.probability for r in rows if r.player_killed) / mass
            expected_damage = sum(r.probability * r.damage_to_player for r in rows) / mass
            expected_actions = sum(r.probability * len(r.sequence) for r in rows) / mass
            damage_mass: Dict[int, float] = {}
            for r in rows:
                damage_mass[r.damage_to_player] = damage_mass.get(r.damage_to_player, 0.0) + r.probability / mass
            damage_dist = tuple(sorted(damage_mass.items())) or ((0, 1.0),)
            control_returns = sum(
                r.probability for r in rows
                if r.state.player_turn and not r.state.player_dead and not r.state.load_boundary
            ) / mass
            load_boundary = sum(r.probability for r in rows if r.state.load_boundary and not r.player_killed) / mass
            unresolved = sum(
                r.probability for r in rows
                if not r.player_killed and not r.state.player_turn and not r.state.load_boundary and r.state.shells > 0
            ) / mass
            mode = "bounded_beam"

        worst = max((d for d, p in damage_dist if p > 1e-15), default=0)
        any_damage = sum(p for d, p in damage_dist if d >= 1)
        two_plus = sum(p for d, p in damage_dist if d >= 2)

        if rows is None:
            rows = self._beam_outcomes(state)
        beam_mass = sum(r.probability for r in rows) or 1.0
        top = sorted(rows, key=lambda r: (r.player_killed, r.damage_to_player, r.probability), reverse=True)[:6]
        top_rows = tuple((r.probability / beam_mass, r.sequence, r.damage_to_player, r.player_killed) for r in top)

        risk = (
            1450.0 * lethal
            + 165.0 * expected_damage
            + 180.0 * two_plus
            + 6.0 * expected_actions
            + 80.0 * unresolved
        )
        return DealerComboForecast(
            lethal, expected_damage, expected_actions, worst, damage_dist, any_damage,
            two_plus, control_returns, load_boundary, unresolved, mode, retained_mass,
            top_rows, risk
        )
