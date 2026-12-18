from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..core import ADRENALINE, BEER, BLANK, BURNER_PHONE, CIGARETTE, EXPIRED_MEDICINE, INVERTER, LIVE, MAGNIFIER
from .context import TacticalContext
from .opponent_combo import (
    DealerControlEndpoint,
    DealerMemory,
    DealerPrivateHypothesis,
    OriginalDealerComboPredictor,
)
from .planning import (
    Beliefs,
    ComboState,
    action_key,
    apply_player_action,
    bag_to_dict,
    legal_player_actions,
    normalize_beliefs,
)


def _remove_first(order: Tuple[str, ...], item: str) -> Tuple[str, ...]:
    xs = list(order)
    try:
        xs.remove(item)
    except ValueError:
        return order
    return tuple(xs)


def _flip_known_current(memory: DealerMemory) -> DealerMemory:
    known = {int(k): int(v) for k, v in memory.known_positions}
    if 0 in known:
        known[0] = BLANK if known[0] == LIVE else LIVE
    return memory.replace(known_shell=None, target=None, known_positions=tuple(sorted(known.items())))


def _shift_known(memory: DealerMemory) -> DealerMemory:
    shifted = tuple(sorted((int(pos) - 1, int(shell)) for pos, shell in memory.known_positions if int(pos) > 0))
    return memory.replace(known_shell=None, target=None, known_positions=shifted)


def memory_after_player_action(memory: DealerMemory, action: dict, transition_observation: str = "") -> DealerMemory:
    """Update hidden dealer memory/order after a visible PLAYER action.

    The public agent does not know the hidden order itself; each hypothesis carries one
    possible fixed order.  Removing an item therefore removes the first matching copy
    from that hypothesis only, never re-randomizing the remainder.
    """
    dorder = memory.dealer_order
    porder = memory.player_order
    typ = action.get("type")
    item = action.get("item")
    steal = action.get("steal")

    if typ == "USE_ITEM":
        if item == ADRENALINE:
            porder = _remove_first(porder, ADRENALINE)
            if steal:
                dorder = _remove_first(dorder, str(steal))
        elif item:
            porder = _remove_first(porder, str(item))

        mem = memory.replace(dealer_order=dorder, player_order=porder, known_shell=None, target=None)
        if steal == CIGARETTE:
            # HandManager.RemoveItem_Remote erases this entry from the cached scan.
            count=memory.previous_scan_cigs_count
            if count is None:count=memory.dealer_order.count(CIGARETTE)
            count=max(0,count-1)
            mem=mem.replace(previous_scan_cigs_count=count,previous_scan_cigs=count>0)
        if item == INVERTER or (item == ADRENALINE and steal == INVERTER):
            mem = _flip_known_current(mem)
        elif item == BEER or (item == ADRENALINE and steal == BEER):
            mem = _shift_known(mem)
        return mem

    if typ == "SHOOT":
        return _shift_known(memory.replace(dealer_order=dorder, player_order=porder))
    return memory.replace(dealer_order=dorder, player_order=porder, known_shell=None, target=None)


@dataclass(frozen=True)
class PrivateTrackerTrace:
    mode: str
    hypothesis_count: int
    retained_probability_mass: float
    exact_order_prior: bool
    filter_fallback: bool
    dealer_actions_observed: int = 0
    posterior_conditioned: bool = False


class DealerPrivateBeliefTracker:
    """Online posterior over OriginalDealer hidden order + private shell memory.

    The tracker only uses successive public observations and the player's own chosen
    action.  It never reads replay/debug hidden fields.  Between two PLAYER decisions
    it propagates every retained hypothesis through the exact OriginalDealer policy,
    then conditions on the next public state.  Small order spaces are enumerated;
    larger ones use a deterministic stratified order sample and probability beam.
    """

    def __init__(
        self,
        predictor: Optional[OriginalDealerComboPredictor] = None,
        *,
        max_order_hypotheses: int = 192,
        max_posterior_hypotheses: int = 384,
        exact_update_complexity_limit: int = 2600,
        sampled_update_hypotheses: int = 28,
        bounded_update_outcomes: int = 24,
    ):
        self.predictor = predictor or OriginalDealerComboPredictor(max_actions=16)
        self.max_order_hypotheses = max(24, int(max_order_hypotheses))
        self.max_posterior_hypotheses = max(48, int(max_posterior_hypotheses))
        self.exact_update_complexity_limit = max(500, int(exact_update_complexity_limit))
        self.sampled_update_hypotheses = max(8, int(sampled_update_hypotheses))
        self.bounded_update_outcomes = max(8, int(bounded_update_outcomes))
        self.hypotheses: Tuple[DealerPrivateHypothesis, ...] = tuple()
        self.prev_ctx: Optional[TacticalContext] = None
        self.prev_action: Optional[dict] = None
        self.last_trace = PrivateTrackerTrace("uninitialized", 0, 1.0, True, False)

    def reset(self) -> None:
        self.hypotheses = tuple()
        self.prev_ctx = None
        self.prev_action = None
        self.last_trace = PrivateTrackerTrace("reset", 0, 1.0, True, False)

    def _initialize(self, state: ComboState) -> Tuple[DealerPrivateHypothesis, ...]:
        exact_orders = (
            self.predictor._order_count(state.dealer_items)
            * (self.predictor._order_count(state.my_items) if any(i == ADRENALINE for i, _ in state.dealer_items) else 1)
        ) <= self.max_order_hypotheses
        hs = self.predictor.initial_private_hypotheses(state, max_orders=self.max_order_hypotheses)
        self.last_trace = PrivateTrackerTrace(
            "exact_order_prior" if exact_orders else "sampled_order_prior",
            len(hs), 1.0, exact_orders, False,
        )
        return hs

    @staticmethod
    def _same_load(a: TacticalContext, b: TacticalContext) -> bool:
        return (a.group, a.stage, a.load) == (b.group, b.stage, b.load)

    @staticmethod
    def _public_match(endpoint: ComboState, current: ComboState) -> Optional[Beliefs]:
        if endpoint.hp != current.hp or endpoint.dealer_hp != current.dealer_hp:
            return None
        if endpoint.max_hp != current.max_hp or endpoint.dealer_max_hp != current.dealer_max_hp:
            return None
        if endpoint.my_items != current.my_items or endpoint.dealer_items != current.dealer_items:
            return None
        if endpoint.self_cuffed != current.self_cuffed or endpoint.dealer_cuffed != current.dealer_cuffed:
            return None
        if endpoint.self_sawed != current.self_sawed or endpoint.dealer_sawed != current.dealer_sawed:
            return None
        if endpoint.shells != current.shells:
            return None
        public = set(current.beliefs)
        inter = normalize_beliefs(seq for seq in endpoint.beliefs if seq in public)
        return inter or None

    @staticmethod
    def _stratified_subset(
        hypotheses: Tuple[DealerPrivateHypothesis, ...], n: int
    ) -> Tuple[DealerPrivateHypothesis, ...]:
        if len(hypotheses) <= n:
            return hypotheses
        rows = [h for h in hypotheses if h.probability > 1e-15]
        total = sum(h.probability for h in rows) or 1.0
        cdf = []
        acc = 0.0
        for h in rows:
            acc += h.probability / total
            cdf.append((acc, h))
        picked = []
        for i in range(n):
            q = (i + 0.5) / n
            for edge, h in cdf:
                if q <= edge:
                    picked.append(h)
                    break
        # Merge duplicate picks and preserve their represented mass approximately.
        counts: Dict[Tuple[Beliefs, DealerMemory], int] = {}
        examples: Dict[Tuple[Beliefs, DealerMemory], DealerPrivateHypothesis] = {}
        for h in picked:
            key = (h.beliefs, h.memory)
            counts[key] = counts.get(key, 0) + 1
            examples[key] = h
        return tuple(
            DealerPrivateHypothesis(count / n, examples[key].beliefs, examples[key].memory)
            for key, count in counts.items()
        )

    def _cap_and_normalize(self, rows: Iterable[DealerPrivateHypothesis]) -> Tuple[Tuple[DealerPrivateHypothesis, ...], float]:
        merged: Dict[Tuple[Beliefs, DealerMemory], float] = {}
        for h in rows:
            if h.probability <= 1e-15 or not h.beliefs:
                continue
            key = (h.beliefs, h.memory)
            merged[key] = merged.get(key, 0.0) + float(h.probability)
        packed = [DealerPrivateHypothesis(p, b, m) for (b, m), p in merged.items()]
        packed.sort(key=lambda h: h.probability, reverse=True)
        total = sum(h.probability for h in packed)
        if total <= 1e-15:
            return tuple(), 0.0
        retained = total
        if len(packed) > self.max_posterior_hypotheses:
            packed = packed[: self.max_posterior_hypotheses]
            retained = sum(h.probability for h in packed)
        norm = sum(h.probability for h in packed) or 1.0
        return tuple(DealerPrivateHypothesis(h.probability / norm, h.beliefs, h.memory) for h in packed), retained / total

    def observe(self, ctx: TacticalContext) -> Tuple[DealerPrivateHypothesis, ...]:
        current = ComboState.from_context(ctx)
        if self.prev_ctx is None or self.prev_action is None or not self._same_load(self.prev_ctx, ctx):
            self.hypotheses = self._initialize(current)
            self.prev_ctx = ctx
            return self.hypotheses

        prev_public = ComboState.from_context(self.prev_ctx)
        priors = self.hypotheses or self._initialize(prev_public)
        update_complexity = max(1, len(priors)) * max(1, len(prev_public.beliefs)) * max(1, prev_public.shells)
        # A long complicated dealer window can collapse into a tiny life-or-death
        # endgame.  Re-run that one posterior update exactly when the *current* state
        # is small and the player is fragile; this recovers Phone/order information
        # that a coarse beam must not discard at the moment it matters most.
        force_exact_rescue = current.shells <= 4 and current.hp <= 2 and prev_public.shells <= 8
        exact_update = force_exact_rescue or update_complexity <= self.exact_update_complexity_limit
        active_priors = priors if exact_update else self._stratified_subset(priors, self.sampled_update_hypotheses)
        candidates: List[DealerPrivateHypothesis] = []
        propagated_mass = 0.0
        for h in active_priors:
            hstate = prev_public.replace(beliefs=h.beliefs)
            trans = apply_player_action(hstate, self.prev_action)
            for t in trans:
                if t.probability <= 1e-15:
                    continue
                mem = memory_after_player_action(h.memory, self.prev_action, t.observation)
                base_w = h.probability * t.probability
                if t.state.player_dead or t.state.stage_won or t.state.load_boundary:
                    endpoints = (DealerControlEndpoint(1.0, t.state, mem, 0, 0),)
                elif t.state.player_turn:
                    endpoints = (DealerControlEndpoint(1.0, t.state, mem, 0, 0),)
                else:
                    if exact_update:
                        endpoints = self.predictor.control_endpoints(t.state, mem)
                        local_retained = 1.0
                    else:
                        endpoints, local_retained = self.predictor.control_endpoints_bounded(
                            t.state, mem, remaining=min(8, self.predictor.max_actions),
                            max_outcomes=self.bounded_update_outcomes,
                        )
                    propagated_mass += base_w * local_retained
                if t.state.player_dead or t.state.stage_won or t.state.load_boundary or t.state.player_turn:
                    propagated_mass += base_w
                for ep in endpoints:
                    inter = self._public_match(ep.state, current)
                    if inter is None:
                        continue
                    candidates.append(DealerPrivateHypothesis(base_w * ep.probability, inter, ep.memory))

        posterior, retained = self._cap_and_normalize(candidates)
        if not exact_update:
            retained *= min(1.0, propagated_mass)
        fallback = not posterior
        if fallback:
            posterior = self._initialize(current)
            mode = "filter_fallback_prior"
            retained = 0.0
        else:
            if exact_update and retained >= 0.999999:
                mode = "online_exact_filter"
            else:
                mode = "online_beam_filter"
        self.hypotheses = posterior
        prev_steps = int(self.prev_ctx.observation.get("total_steps", 0))
        cur_steps = int(ctx.observation.get("total_steps", 0))
        dealer_actions_observed = max(0, cur_steps - prev_steps - 1)
        inherited_private = any(h.memory.known_positions for h in priors)
        posterior_conditioned = bool(inherited_private or dealer_actions_observed > 0)
        if dealer_actions_observed == 0 and not inherited_private and not fallback:
            mode = "online_no_dealer_update"
        self.last_trace = PrivateTrackerTrace(
            mode, len(posterior), retained, self.last_trace.exact_order_prior, fallback,
            dealer_actions_observed, posterior_conditioned,
        )
        self.prev_ctx = ctx
        return posterior

    def record_action(self, action: dict) -> None:
        self.prev_action = dict(action)

    def trace_dict(self) -> dict:
        t = self.last_trace
        # Aggregate which positions the dealer may privately know.
        pos_mass: Dict[int, Dict[int, float]] = {}
        order_prefix: Dict[str, float] = {}
        for h in self.hypotheses:
            for pos, shell in h.memory.known_positions:
                pos_mass.setdefault(int(pos), {LIVE: 0.0, BLANK: 0.0})[int(shell)] += h.probability
            first = h.memory.dealer_order[0] if h.memory.dealer_order else "<empty>"
            order_prefix[first] = order_prefix.get(first, 0.0) + h.probability
        return {
            "mode": t.mode,
            "hypothesis_count": t.hypothesis_count,
            "retained_probability_mass": round(t.retained_probability_mass, 6),
            "exact_order_prior": t.exact_order_prior,
            "filter_fallback": t.filter_fallback,
            "dealer_actions_observed": t.dealer_actions_observed,
            "posterior_conditioned": t.posterior_conditioned,
            "private_known_position_marginals": {
                str(pos): {"live": round(v[LIVE], 6), "blank": round(v[BLANK], 6)}
                for pos, v in sorted(pos_mass.items())
            },
            "dealer_order_first_item_posterior": {k: round(v, 6) for k, v in sorted(order_prefix.items())},
        }


@dataclass(frozen=True)
class TacticalActionProfile:
    action: dict
    death_probability: float
    stage_win_probability: float
    load_survival_probability: float
    control_return_probability: float
    unresolved_probability: float
    expected_player_hp: float
    expected_dealer_hp: float
    value: float


class PrivateAwareTacticalSolver:
    """Small-state POMDP solver over dealer private-order/memory hypotheses.

    It exactly branches player-observed outcomes and OriginalDealer control windows.
    At each future PLAYER information set it re-optimizes over legal actions.  The
    solver is deliberately gated to small states; large states should use rollout.
    """

    def __init__(self, predictor: OriginalDealerComboPredictor, *, max_depth: int = 5, max_nodes: int = 5000):
        self.predictor = predictor
        self.max_depth = max(2, int(max_depth))
        self.max_nodes = max(500, int(max_nodes))
        self.nodes = 0

    @staticmethod
    def _group_key(state: ComboState, obs_label: str) -> tuple:
        # Only information available through the PublicAgent API is used.  The action
        # result label is included for player-private items (magnifier/phone/medicine)
        # because that result is reflected in the player's own knowledge.
        return (
            state.hp, state.dealer_hp, state.my_items, state.dealer_items,
            state.self_cuffed, state.dealer_cuffed, state.self_sawed, state.dealer_sawed,
            state.shells, state.stage_won, state.player_dead, state.load_boundary,
            obs_label,
        )

    @staticmethod
    def _public_from_group(rows: Sequence[Tuple[float, ComboState, DealerMemory]]) -> ComboState:
        rep = rows[0][1]
        beliefs = normalize_beliefs(seq for _w, st, _m in rows for seq in st.beliefs)
        return rep.replace(beliefs=beliefs, player_turn=True)

    @staticmethod
    def _normalize_rows(rows: Sequence[Tuple[float, ComboState, DealerMemory]]) -> Tuple[Tuple[float, ComboState, DealerMemory], ...]:
        total = sum(w for w, _s, _m in rows) or 1.0
        return tuple((w / total, s, m) for w, s, m in rows if w > 1e-15)

    def _boundary_value(self, state: ComboState) -> Tuple[float, float, float, float, float, float, float]:
        if state.player_dead:
            return 1.0, 0.0, 0.0, 0.0, 0.0, float(state.hp), float(state.dealer_hp)
        if state.stage_won:
            return 0.0, 1.0, 0.0, 0.0, 0.0, float(state.hp), float(state.dealer_hp)
        if state.load_boundary or state.shells <= 0:
            return 0.0, 0.0, 1.0, 0.0, 0.0, float(state.hp), float(state.dealer_hp)
        return 0.0, 0.0, 0.0, 1.0, 0.0, float(state.hp), float(state.dealer_hp)

    @staticmethod
    def _score(death: float, win: float, load: float, control: float, unresolved: float, hp: float, dhp: float) -> float:
        # Endless-oriented tactical utility: stage win is best; reaching a fresh load
        # alive is nearly as important.  Death is already zero utility.  Small HP and
        # dealer-damage terms break genuinely tied survival probabilities.
        return 1.0 * win + 0.78 * load + 0.46 * control + 0.08 * unresolved + 0.012 * hp - 0.006 * dhp

    def _evaluate_action(
        self,
        public_state: ComboState,
        rows: Tuple[Tuple[float, ComboState, DealerMemory], ...],
        action: dict,
        depth: int,
    ) -> TacticalActionProfile:
        groups: Dict[tuple, List[Tuple[float, ComboState, DealerMemory]]] = {}
        boundary_rows: List[Tuple[float, ComboState, DealerMemory]] = []
        for prior_w, hstate, memory in rows:
            for t in apply_player_action(hstate, action):
                w = prior_w * t.probability
                if w <= 1e-15:
                    continue
                mem = memory_after_player_action(memory, action, t.observation)
                if t.state.player_dead or t.state.stage_won or t.state.load_boundary:
                    boundary_rows.append((w, t.state, mem))
                    continue
                if t.state.player_turn:
                    groups.setdefault(self._group_key(t.state, t.observation), []).append((w, t.state, mem))
                    continue
                for ep in self.predictor.control_endpoints(t.state, mem):
                    ew = w * ep.probability
                    if ep.state.player_dead or ep.state.stage_won or ep.state.load_boundary:
                        boundary_rows.append((ew, ep.state, ep.memory))
                    elif ep.state.player_turn:
                        groups.setdefault(self._group_key(ep.state, "dealer_window_end"), []).append((ew, ep.state, ep.memory))
                    else:
                        boundary_rows.append((ew, ep.state, ep.memory))

        death = win = load = control = unresolved = hp_sum = dhp_sum = 0.0
        for w, st, _m in boundary_rows:
            d, sw, ld, ct, un, hp, dhp = self._boundary_value(st)
            death += w * d; win += w * sw; load += w * ld; control += w * ct; unresolved += w * un
            hp_sum += w * hp; dhp_sum += w * dhp

        for grows in groups.values():
            group_mass = sum(w for w, _s, _m in grows)
            if group_mass <= 1e-15:
                continue
            norm = self._normalize_rows(grows)
            pub = self._public_from_group(grows)
            self.nodes += 1
            if depth <= 1 or self.nodes >= self.max_nodes:
                # Reaching a player decision alive is valuable but still unresolved.
                control += group_mass
                hp_sum += group_mass * sum(w * st.hp for w, st, _m in norm)
                dhp_sum += group_mass * sum(w * st.dealer_hp for w, st, _m in norm)
                continue
            legal = legal_player_actions(pub)
            if not legal:
                control += group_mass
                continue
            child_profiles = [self._evaluate_action(pub, norm, a, depth - 1) for a in legal]
            best = max(child_profiles, key=lambda p: (p.value, -p.death_probability, p.stage_win_probability))
            death += group_mass * best.death_probability
            win += group_mass * best.stage_win_probability
            load += group_mass * best.load_survival_probability
            control += group_mass * best.control_return_probability
            unresolved += group_mass * best.unresolved_probability
            hp_sum += group_mass * best.expected_player_hp
            dhp_sum += group_mass * best.expected_dealer_hp

        total = death + win + load + control + unresolved
        if total < 1.0 - 1e-9:
            unresolved += max(0.0, 1.0 - total)
        value = self._score(death, win, load, control, unresolved, hp_sum, dhp_sum)
        return TacticalActionProfile(action, death, win, load, control, unresolved, hp_sum, dhp_sum, value)

    def solve(
        self,
        public_state: ComboState,
        hypotheses: Tuple[DealerPrivateHypothesis, ...],
        legal_actions: Sequence[dict],
        *,
        depth_limit: Optional[int] = None,
        node_limit: Optional[int] = None,
    ) -> Tuple[TacticalActionProfile, ...]:
        self.nodes = 0
        depth = self.max_depth if depth_limit is None else max(1, int(depth_limit))
        old_node_budget = self.max_nodes
        if node_limit is not None:
            self.max_nodes = max(100, int(node_limit))
        if not hypotheses:
            hypotheses = self.predictor.initial_private_hypotheses(public_state, max_orders=128)
        rows: List[Tuple[float, ComboState, DealerMemory]] = []
        for h in hypotheses:
            if not h.beliefs or h.probability <= 1e-15:
                continue
            rows.append((h.probability, public_state.replace(beliefs=h.beliefs), h.memory))
        norm = self._normalize_rows(rows)
        try:
            profiles = [self._evaluate_action(public_state, norm, dict(a), depth) for a in legal_actions]
            return tuple(sorted(profiles, key=lambda p: (p.value, -p.death_probability, p.stage_win_probability), reverse=True))
        finally:
            self.max_nodes = old_node_budget
