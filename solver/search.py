"""Deadline-bounded information-set expectimax using emlp's rules.

Public decisions maximize AFTER grouping indistinguishable observations. Hidden
shells and dealer memory are never included in the public observation key.
This remains a bounded heuristic, not a proof of optimal play.
"""
from __future__ import annotations
from collections import Counter, defaultdict, deque
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
import time
import math
from buckshot_don.core import LIVE, BLANK, MAGNIFIER, BURNER_PHONE, CIGARETTE, EXPIRED_MEDICINE, ITEM_VALUE
from item_value_measured import (MEASURED_ITEM_VALUE, MEASURED_ITEM_SHAPE, MEASURED_MEAN,
                                 MEASURED_SHAPE_MEAN)
from buckshot_don.strong_rule.planning import ComboState, bag_from_dict, bag_count, bag_change, legal_player_actions, apply_player_action, action_key, normalize_beliefs
from buckshot_don.strong_rule.opponent_combo import OriginalDealerComboPredictor, DealerMemory
from buckshot_don.strong_rule.private_belief import memory_after_player_action
from death_proof import verify_state as prove_no_death

ITEM_NAMES = {'magnifying glass':'MAGNIFIER','beer':'BEER','cigarettes':'CIGARETTE',
 'handsaw':'HANDSAW','handcuffs':'HANDCUFFS','expired medicine':'EXPIRED_MEDICINE',
 'burner phone':'BURNER_PHONE','adrenaline':'ADRENALINE','inverter':'INVERTER'}

def item_name(x):
    return ITEM_NAMES.get(x, x)

@lru_cache(maxsize=8192)
def _item_points_cached(bag, unit, model):
    """See Solver.item_points. Pure in all three arguments, so a plain lru_cache is enough."""
    if model == 'flat':
        return unit * sum(count for _, count in bag)
    if model == 'measured':
        # Measured SHAPE at the historical level: the nine numbers come from
        # tests/bench_item_subset_scan.py (full-factorial, exact cells only), rescaled so their mean
        # is MEAN_ITEM_VALUE, so the item-versus-HP exchange rate is untouched and only WHICH item is
        # worth more changes. The divisor is the SHAPE's own mean, which the generator sets to
        # MEAN_ITEM_VALUE; using MEASURED_MEAN here instead was a real bug (it silently made every
        # item 3.97x cheaper and was caught by the smoke test).
        return unit * math.fsum(MEASURED_ITEM_SHAPE.get(item, MEASURED_SHAPE_MEAN) * count
                                for item, count in bag) / MEASURED_SHAPE_MEAN
    if model == 'measured_level':
        # Same shape, but at the level the measurement actually found: with MEASURED_MEAN >>
        # MEAN_ITEM_VALUE this divides by the smaller legacy mean, so the average item is worth
        # what it was measured to be worth rather than what it used to be assumed to be worth.
        # This is a DIFFERENT hypothesis from the shape and is measured as its own arm.
        return unit * math.fsum(MEASURED_ITEM_VALUE.get(item, MEASURED_MEAN) * count
                                for item, count in bag) / MEAN_ITEM_VALUE
    return unit * math.fsum(ITEM_UNIT_VALUE.get(item, MEAN_ITEM_VALUE) * count
                            for item, count in bag) / MEAN_ITEM_VALUE

# How the leaf heuristic values an item.
#
#   'typed' -- per-type values, so spending expired medicine is cheaper than spending
#              adrenaline. Until this existed the heuristic counted items and ignored their
#              type: every one of the nine was worth exactly 1.20, and the per-type table
#              (ITEM_VALUE, used by the core.py research agent) was never imported here. The
#              live search therefore could not express "use the junk item, keep the good one".
#   'flat'  -- the previous behaviour, kept so the change can be measured against it.
#   'measured'      -- the MEASURED shape (solver/item_value_measured.py, generated from a
#              full-factorial scan) at the historical level: the mean item is still worth
#              PLAYER_ITEM_UNIT, so the HP-versus-items exchange rate is untouched and only the
#              ordering changes. Measured effect on 198 real positions: 4 answers changed,
#              win delta -0.00003 (1 better, 1 worse) -- inert, so it is NOT the default.
#   'measured_level' -- the same shape at the level the measurement found (about 4x). Measured
#              effect: 31/198 answers changed and 28 of them for the worse against 4 better, so
#              this arm is REJECTED. It ships only because the rejection has to be reproducible.
#
# A copy is taken rather than aliasing core.ITEM_VALUE, because apply_item_value_preset()
# mutates that dict in place; the live model should not change under a running service.
ITEM_UNIT_VALUE = {item: float(value) for item, value in ITEM_VALUE.items()}
MEAN_ITEM_VALUE = sum(ITEM_UNIT_VALUE.values()) / len(ITEM_UNIT_VALUE)
# Per-item weights, unchanged from before: the player item term averaged 1.2 and the dealer
# term 1.0. Scaling the table so its MEAN stays there keeps the HP-versus-items exchange rate
# exactly as it was and isolates one change -- items are now valued by type.
PLAYER_ITEM_UNIT = 1.2
DEALER_ITEM_UNIT = 1.0
ITEM_VALUE_MODELS = ('typed', 'flat', 'measured', 'measured_level')
DEFAULT_ITEM_VALUE_MODEL = 'typed'

# Leaf weights for the two health bars, and the expired-medicine branch model. The medicine
# numbers are the ones planning._apply_effective_item uses, which were checked against the
# game source: MedicineManager.UseMedicine does health_player -= 1 on the failure branch and
# DeathManager.MedicineDeath only kills at 0, while HealthCounter caps the +2 heal at
# roundArray[0].startingHealth -- the same value the overlay reports as max_hp.
PLAYER_HP_UNIT = 12.0
DEALER_HP_UNIT = 9.0
MEDICINE_SUCCESS_PROB = 0.5
MEDICINE_HEAL = 2
MEDICINE_FAIL_DAMAGE = 1

# How a HELD gamble item is valued at a leaf.
#
#   'option' -- a held expired medicine is worth at least what one use of it is worth to the
#               model right now, because that same use stays available on every later turn and
#               later turns are strictly better informed. The item survives the reload, the HP
#               the gamble is about survives the reload, the next load announces the new
#               chamber's live/blank counts before anybody acts, and the player always acts
#               first after a load (3813 of 3813 recorded reloads). So spending it early buys
#               only protection inside the current chamber -- which the search already
#               measures through its own outcome distribution -- and pays for it by throwing
#               away the better-informed use.
#
#               Example of 'face' cost: the solver ate an expired medicine
#               on the last shell of magazine 3 (hp 2 against a dealer on 4, the last shell
#               flipped to live by an inverter, no death risk left in that chamber, one item
#               in hand, nowhere near the 8-slot cap). The leaf priced the medicine it was
#               holding at its face value (1.44) but the gamble at +6, so the gamble won by
#               4.56 and its 50% failure branch carried 1 HP into magazine 4. The same model,
#               asked about magazine 4 at 1 HP versus 2 HP, values that one HP at +30.9 (the
#               chamber's death risk goes 0.25 -> 0.00). With 'option' both lines come to
#               3.000 and the existing tie-break -- fewest items spent -- keeps the medicine.
#   'face'   -- the previous behaviour, kept so the change can be measured against it.
DEFER_OPTION_MODELS = ('option', 'face')
DEFAULT_DEFER_OPTION_MODEL = 'option'

# How the dealer's turn is expanded (README 4.1).
#
#   'step'   -- one dealer action per level, which is what the live search has always done. It
#               costs one search level per action, and an action that leaves the dealer in
#               control (a blank shot at itself, an item that does not end the turn) recurses
#               with one less level.
#   'folded' -- the whole turn as ONE transition, using the predictor's exact endpoint recursion
#               (control_endpoints), which already follows the dealer's rules until control
#               leaves it: the player's turn, a load boundary, or the player's death. The turn
#               then costs the tree a single node and no depth.
#
# Measured before writing it (tests/measure_dealer_fold_cost.py, which the handover asked for):
# a real 3000-node search visits ~1000 dealer nodes (median 3 worlds each), and folding costs
# 0.03-0.14 ms per world for small profiles (1-2 shells, <=2 items), 0.32-0.50 ms for 4 shells
# with 5 items, and 2.3-4.7 ms for 5-6 shells with 6 items -- against 0.017-0.073 ms per world
# for one step of the live expansion. So this is 2-70x MORE CPU per dealer node, and it only
# pays back the levels a turn would have cost. It is therefore bounded here rather than
# unconditional (see FOLD_MAX_ACTIONS), and the default follows the A/B in
# tests/verify_dealer_turn_fold.py.
#
# Correction to 4.1 as written: folding alone does NOT remove the mean-field order bias. The
# endpoint recursion calls the same `_action_cases` marginal at every step, exactly like the step
# expansion does, so the "items skipped by the scan stay at the front" error (README 2.4/5.5)
# survives the fold. Removing it needs the order enumerated inside the turn (the `sampled` order
# model), which the same measurement prices at ~50 ms per position -- not a search-time option.
DEALER_TURN_MODELS = ('step', 'folded')
DEFAULT_DEALER_TURN_MODEL = 'folded'

# How the dealer's item scan is modelled, i.e. what happens to items the scan SKIPS.
#
#   'counted' -- the live rule: at every scan, re-derive the next usable item from the item
#                COUNTS (P(type i) = count_i / total usable count). This is exact for the first
#                scan of a turn, and it is the model the accuracy script has always measured.
#   'front'   -- carry the items the scan skipped, which stay at the front of the list
#                (DealerIntelligence restarts its scan from the head after every use), and
#                compute the next action from the exact closed form instead of a count average.
#
# Measured (tests/verify_front_scan_model.py, same state and same private memory in every arm):
# 'counted' is exact on 6 of the 7 inventories the accuracy script uses and off by 0.0833 on the
# one with a duplicate BEER; on recorded positions it is off by 0.000-0.075. 'front' is exact on
# all seven and equal-or-better on the recorded ones. It costs far more, though: 15 ms to 3.5 s
# per dealer turn against 1.4-5 ms, and a search visits about a thousand dealer turns, so 'front'
# is NOT enabled by default. It exists for analysis, and because it is the correctness reference
# the cheaper model is measured against.
#
# 'front_cap' (request field, default off = exact) keeps only that many front hypotheses per scan,
# weight-pruned. Measured cost/accuracy curve (tests/verify_front_scan_model.py and the cap sweep
# in the notes): one hypothesis is NOT enough -- it reintroduces the whole 0.0833 error -- while
# TWO already reproduce the exact distribution on every case measured, at roughly a tenth to a
# half of the exact model's cost. It is still several times the count model, so it stays opt-in.
#
# NOTE: an earlier version of this measurement gave the exact arm a blank dealer memory, which
# dropped known_shell/target/cigarette history and inflated the gap to 0.3-0.7. Those numbers
# were an artifact of the comparison, not a property of the model.
DEALER_SKIP_MODELS = ('counted', 'front', 'gated')
DEFAULT_DEALER_SKIP_MODEL = 'counted'
# 'gated': use the exact scan model ('front' machinery) only for the dealer turns where the
# count marginal can actually drift -- an item blocked on the dealer's knowledge sitting next to
# an item that can change it (see knowledge_gate). Measured need for it, and the two-hypothesis
# cap it uses, in tests/dealer_policy_diff.py / 交接说明 15.4-15.5.
GATED_FRONT_CAP = 2
FOLD_MAX_ACTIONS = 6
# Folding a turn with a big inventory and many shells is the 2-5 ms case above; past that, one
# node can cost more than a whole search. Boxes bigger than this keep the step expansion.
FOLD_MAX_SHELLS = 5
FOLD_MAX_DEALER_ITEMS = 5

# Star1 chance-node pruning (Ballard's *-minimax bound, applied to a MAX/chance tree).
#
# The tree here alternates PLAYER (max over actions) and CHANCE (the dealer's action cases plus
# the shell outcome within the player's own action), so there is no min node to take a bound
# from. The bound comes from the MAX node instead: once the player node has an action worth
# `bound`, an action whose weighted partial sum already satisfies
#
#     partial + (unsummed mass) x VALUE_CEILING  <=  bound - STAR_MARGIN
#
# cannot reach `bound` no matter what the remaining chance outcomes are, so its remaining
# children need not be expanded at all. Star1 is the same test with the chance node's children
# ordered so the promising ones are summed first.
#
# SOUNDNESS. VALUE_CEILING is a true upper bound on every number value() can return: a terminal
# win is 100 + round_win_residue (itself clamped to <= 30) and every other return is a weighted
# average of such terminals and of linear leaves clamped to +-90. STAR_MARGIN is 1e-6, which is
# 100x the 1e-8 quantisation of the value comparison in value(), so a pruned action cannot even
# tie the running best. That makes the ARGMAX exactly the same one an unpruned search would
# pick; what it does NOT preserve is the reported outcome distribution and plan cost of the
# actions that were pruned below the band, because their unexpanded mass is moved to
# `unresolved`. Those actions are never selected, but risk_key ranks near-ties by exactly those
# numbers, so 'on' is still an answer-changing model and is measured as one (see
# tests/bench_reference_regret.py) rather than argued into the default.
STAR_PRUNING_MODELS = ('off', 'dry', 'on')
DEFAULT_STAR_PRUNING = 'off'
STAR_MARGIN = 1e-6
VALUE_CEILING = 100.0 + 30.0

# "Stop when no better strategy has turned up for X seconds" -- the budget the panel uses
# instead of a fixed clock in the background-精算 mode (10/A4).
#
# This is a BUDGET policy, not a search-quality change: the same iterative deepening, stopped by
# a different rule, so it must be judged on whether the answer it returns is the one a longer
# search would have returned. `stall_seconds = 0` disables it and leaves `seconds`/`max_nodes`
# in charge, which is the default and the only configuration the recorded corpus has ever run.
#
# The clock resets whenever the layer's best score improves by more than STALL_EPS, so work that
# is still finding something keeps going; it is measured from the START of the search, so a
# position that never improves at all still stops after one interval instead of running the
# clock out. STALL_EPS is 1e-6 -- the same order as the quantisation used when comparing values,
# and far below any move the layer-movement probe ever measured (its median was 5.4 points).
STALL_EPS = 1e-6

# The certain-win exit (see Solver.certain_win) is right about the WIN -- a win probability of
# 1.0 cannot be raised -- but it stops before the other candidates are resolved, and one of them
# can be a certainty-PRESERVING improvement.
#
# Items that commute with the winning shot. Using an item does not end the turn
# (planning.apply_player_action), so "use one of these, then take the same winning shot" is a
# certain win too, and the two lines then differ ONLY in round_win_residue:
#
#   CIGARETTE / EXPIRED_MEDICINE -- touch health only, and health resets when the round ends;
#   MAGNIFIER / BURNER_PHONE     -- refine the belief set without changing the chamber.
#
# Everything else breaks the certainty and must NOT be commuted: BEER and INVERTER change the
# chamber, HANDSAW doubles the next shot's damage, HANDCUFFS change the turn order, and
# ADRENALINE applies some other item. EXPIRED_MEDICINE additionally needs hp > 1, because at
# 1 HP its failure branch is fatal and the "certain" win would stop being certain.
#
# Example (2/2 HP plus one cigarette and an expired medicine, dealer on 1 HP,
# 3-shell chamber with 2 live): the search proved SHOOT:OPPONENT a certain win -- win 1.0000,
# unresolved 0.0000, score 102.94 -- and stopped there. Every other candidate was left at
# unresolved 1.0000 carrying a bare cutoff heuristic (EXPIRED_MEDICINE 12.34), so "eat the
# medicine first and then win" was never evaluated at all. Same failure mode as the plan-cache
# chain in 2.6: a value that was never computed outranking nothing in particular.
#
# So the exit is deferred by exactly ONE iterative-deepening layer -- enough for the composite
# line to be seen, since the winning shot sat at the previous depth -- but only when a commuting
# item's use actually improves the residue, and only when one more layer is affordable: the layer
# just finished must have been cheap next to the total budget. The recorded cost of deepening past
# a proven win on a 70-world position was 485 s for no change of advice, and a cheap pre-move test
# must not become a licence to spend that again.
COMMUTING_ITEMS = (CIGARETTE, EXPIRED_MEDICINE, MAGNIFIER, BURNER_PHONE)
PROVEN_WIN_EXTRA_LAYER_FRACTION = 0.02   # the last layer must be <= 2% of the time budget
PROVEN_WIN_EXTRA_LAYER_FLOOR = 0.5       # ... or <= 0.5 s, so short budgets still get a chance

# Cross-reload deal value, the cheapest slice of README 4.2.
#
# Game facts, checked against the source: every round deals each side randi_range(2, 5) items
# (RoundManager.gd:154, endless mode regenerates the batches at SetupRoundArray), and the deal
# stops at the 8-slot grid -- the dealer's loop is "for i in range(numberOfItemsToGrab): if
# numberOfItemsGrabbed_enemy != 8" (ItemManager.gd:346-347), and the player's grab ends with
# NO SPACE once numberOfOccupiedGrids hits 8 (ItemManager.gd:258, :279-299). So the number of NEW
# items a side receives is min(K, 8 - held), K uniform on 2..5, i.e. a free slot is worth
# E[min(K, free+1)] - E[min(K, free)] expected items -- 1.0, 1.0, 0.75, 0.5, 0.25 and then 0.
#
# Measured on the recorded corpus (47 reloads that were not batch boundaries): newly dealt
# counts were 2:15, 3:11, 4:14, 5:7, the nine types came up at 6.5%-14.5% each, and the player
# held 4 or more items in 7 of 47 reloads -- the only region where this term varies at all,
# because both sides are under the cap in every other case and the term is then a constant.
#
#   'expected' -- at reload boundaries, add what a side LOSES by having no room for its next
#                 deal: (unit) x (E[min(K, 8-held)] - E[K]). An expected dealt item is valued
#                 exactly like a held item (the table mean, plus the flat reserve_weight for the
#                 player), which matters: with reserve_weight=1 credited to held items but not to
#                 incoming ones, the flat bonus alone would outbid a freed slot (1.0 > 1.2 is
#                 false, but 1.0 + the item's own face value is) and the slot incentive would
#                 never fire. Valued symmetrically they cancel, and a freed slot at the cap is
#                 worth one expected item -- medicine 2.44 vs 0.90 table units, adrenaline
#                 2.44 vs 3.80, i.e. dump the junk and keep the good stuff.
#                 The part of the deal that is NOT throttled is the same for every line, so it is
#                 not added at all: only lines that fill a grid differ.
#   'off'      -- the previous behaviour, kept so the change can be measured against it.
RELOAD_DEAL_MODELS = ('expected', 'off')
DEFAULT_RELOAD_DEAL_MODEL = 'expected'
GRID_SLOTS = 8
DEAL_MIN, DEAL_MAX = 2, 5


def expected_dealt_items(held):
    """Expected number of NEW items a side receives at the next reload, capped by its free slots."""
    free = max(0, GRID_SLOTS - held)
    return sum(min(k, free) for k in range(DEAL_MIN, DEAL_MAX + 1)) / float(DEAL_MAX - DEAL_MIN + 1)


UNCAPPED_DEAL = expected_dealt_items(0)

# Cross-reload lookahead, the "representative magazine" of 交接说明 13.2 (route 2).
#
# WHAT IS WRONG WITHOUT IT: the boundary leaf is priced by the linear heuristic
# (PLAYER_HP_UNIT*hp - DEALER_HP_UNIT*dealer_hp + items), so the search has no way to express a
# trade that pays off in the NEXT magazine. In one test the solver reported
# P(death)=0.0000 for all 45 decisions of the game (current-chamber scope), then jumped to
# 0.8762 and then 1.0000 at the last reload. The two candidate lines were
#   A  saw the live shell and shoot the dealer now (2 damage, dealer 3 -> 1), versus
#   B  keep the saw and do not commit,
# and A can still lose the game outright on the dealer's 50/50 expired medicine healing him back
# to 3. No linear leaf can see that, because the transaction completes in the next magazine.
#
# WHAT IT DOES: at a leaf whose chamber is over, instead of the linear formula, run one small
# search on a REPRESENTATIVE magazine from the state as it stands. The result is a score in the
# same units (terminal wins are +-100, the inner leaves fall back to the same linear heuristic),
# so it can be substituted directly into heuristic().
#
# THE REPRESENTATIVE MAGAZINE IS A NEW MODEL ASSUMPTION and must be documented as one (13.5).
# It is built from the deal rule itself -- RoundManager.gd:142-157, endless mode:
#     total_shells = randi_range(2, 8)      -> mean 5
#     amount_live  = max(1, total_shells/2) -> integer division: live NEVER exceeds blank
#     amount_blank = total_shells - amount_live
# so a 5-shell magazine carries 2 live and 3 blank, and every one of its C(5,2)=10 orders is a
# world. The construction is a fixed constant, never a runtime draw, so a position always scores
# the same. The player's real health and real items are used; the items are the point of the
# question being asked, and the search already models the slot pressure of the next deal
# (RELOAD_DEAL_MODELS). Cuffs, saw and recovery flags are cleared by the reload itself.
#
# Known limits (13.5): this is an AVERAGE over magazine shapes, so it cannot see "this particular
# game was dealt badly"; it costs one extra search per distinct boundary state (cached, see
# Solver.boundary_values); and the inner leaves are still linear, so the lookahead is exactly one
# magazine deep.
BOUNDARY_LOOKAHEAD_MODELS = ('off', 'sample')
DEFAULT_BOUNDARY_LOOKAHEAD = 'off'
BOUNDARY_SHELLS = 5
BOUNDARY_LIVE = 2
# Budget for ONE inner search, from the measured curve (tests/measure_boundary_lookahead.py,
# report tests/boundary_lookahead_measure.txt). Light boundary inventories (2-3 items a side)
# resolve at 1000 nodes in 195-345 ms; one of them needs 3000. Full inventories (6-7 items, which
# is where a folded dealer turn costs 2-5 ms per world) need 10000 nodes and 2.5-3.8 s and still
# report unresolved 0.4. 1000 nodes is the cheapest arm that resolves a light key completely, and
# it is the default because an inner search that does not resolve is just the linear heuristic
# with an extra bill attached -- the same reason MIN_PLAN_CONFIDENCE exists in plan_cache.
BOUNDARY_NODES = 1000
BOUNDARY_SECONDS = 0.5
# A real 3000-node search meets 118 DISTINCT boundary states (measured), at 3.6 evaluations per
# key. At 0.2-0.8 s each that is 25-90 s of inner work for a search that itself takes seconds,
# so the feature cannot be allowed to run unbounded: outside this budget the leaf keeps the
# linear formula and the shortfall is reported in debug.boundary_lookahead.starved. 120000 inner
# nodes is roughly 120 light keys or 40 full-inventory ones.
BOUNDARY_TOTAL_NODES = 120000
# A node cap alone does not bound WALL TIME: an inner node costs 0.2 ms with a light inventory
# and 1.5 ms with a full one (measured), so 120000 inner nodes is 24-180 s. On a time-budgeted
# live search that would eat the budget the outer search needs. So the lookahead also stops once
# this share of the search's own time budget has been spent, and the leaf falls back to linear.
# A node-budgeted A/B run is unaffected: its deadline is far away, so the arm stays deterministic.
BOUNDARY_TIME_SHARE = 0.5
BOUNDARY_CACHE_ENTRIES = 4096

# The cache is process-wide on purpose, not per search. A search meets ~118 DISTINCT boundary
# states (measured), and the same states come back on later decisions of the same game and on
# other games at the same model settings, so one inner search should serve all of them. The key
# carries the full model signature, and every entry is the value of a pure function of that
# signature, so sharing cannot leak a value between different models. Clear it with
# clear_boundary_cache() (tests do; the service does not). The cache object itself is created
# next to BoundedMap, which is defined below this block.


def representative_chamber(shells=BOUNDARY_SHELLS, live=BOUNDARY_LIVE):
    """Every shell order of the representative magazine, as the public belief support."""
    live = max(1, min(live, shells - 1 if shells > 1 else 1))
    return tuple(sorted(tuple(1 if i in picked else 0 for i in range(shells))
                        for picked in combinations(range(shells), live)))


def representative_magazine_request(public, nodes=BOUNDARY_NODES, seconds=BOUNDARY_SECONDS,
        max_depth=20, dealer_order_model=None, **models):
    """Build the inner request for one boundary state. Pure; used by the solver and by the
    measurement scripts, so the measured object and the shipped object are the same one."""
    inner = {'mode': 'public', 'seconds': seconds, 'max_nodes': nodes, 'max_depth': max_depth,
             'boundary_lookahead': 'off',  # the lookahead is exactly one magazine deep
             'public': {'hp': int(public['hp']), 'max_hp': int(public['max_hp']),
                 'dealer_hp': int(public['dealer_hp']), 'items': list(public['items']),
                 'dealer_items': list(public['dealer_items']),
                 'beliefs': [list(seq) for seq in representative_chamber()],
                 'dealer_phone_prior': [[0, 1.0]], 'endless': True, 'retain_items': True,
                 'self_cuffed': False, 'dealer_cuffed': False, 'sawed': False,
                 'self_recovering': False, 'dealer_recovering': False}}
    if dealer_order_model is not None:
        # The order model is read from inside `public`, not from the top level (see
        # dealer_order_model()); passing it anywhere else would be silently ignored.
        inner['public']['dealer_order_model'] = dealer_order_model
    for key, value in models.items():
        if value is not None:
            inner[key] = value
    return inner

# How the dealer's hidden inventory order is modelled. This is the single largest cost factor
# in a public search, because worlds = beliefs x order_hypotheses x phone_masks and every tree
# node pushes every world through the rules.
#
#   'uniform' -- one world. opponent_combo derives the distribution over the dealer's next
#                action from the inventory multiset. For the first action that is the EXACT
#                average over all uniformly random orderings (P(type i is first actionable)
#                = count_i / sum(counts)), not a sample estimate; measured identical to full
#                enumeration on every test bag. Cost factor: 1.
#   'sampled' -- the previous behaviour: keep up to 128 concrete orderings and average over
#                them with equal weight. Cost factor: up to 128, and the set is a sample of
#                the ordering space rather than a posterior over it.
DEFAULT_DEALER_ORDER_MODEL = 'uniform'
DEALER_ORDER_MODELS = ('uniform', 'sampled')
MAX_ORDER_HYPOTHESES = 128

# Whether Solver.solve() folds the belief support out of the world product before searching;
# see collapse_group, which is where the measurement and the soundness argument live.  It is a
# re-representation and changes no published number, so it is on by default; the request field
# exists so an A/B can turn it off (and so plan_cache.signature can tell the two apart).
DEFAULT_COLLAPSE_WORLDS = True

def dealer_order_model(req):
    """Read the order model from a request, validating the value."""
    model = (req.get('public') or {}).get('dealer_order_model', DEFAULT_DEALER_ORDER_MODEL)
    return validate_dealer_order_model(model)

def validate_dealer_order_model(model):
    if model not in DEALER_ORDER_MODELS:
        raise ValueError('Invalid dealer order model')
    return model

def dealer_order_hypotheses(state, model=None):
    """Return ``[(probability, DealerMemory)]`` for the dealer's hidden inventory order."""
    # Resolve AND validate the same value. This used to resolve the default for the 'sampled'
    # test and then validate the raw argument, so calling it with no model at all raised
    # ValueError('Invalid dealer order model') from validate_dealer_order_model(None) --
    # latent since from_request always passes a model explicitly, found 2026-09-17 while
    # building a hand-made group for the survival-proof tests.
    model = validate_dealer_order_model(
        DEFAULT_DEALER_ORDER_MODEL if model is None else model)
    if model == 'sampled':
        prior = OriginalDealerComboPredictor().initial_private_hypotheses(state, max_orders=MAX_ORDER_HYPOTHESES)
        return [(x.probability, x.memory) for x in prior]
    # The dealer's private shell memory is still tracked; only the ordering is dropped, and
    # opponent_combo then marginalises over it analytically instead of enumerating it.
    return [(1.0, DealerMemory(ordered=False))]

# Candidates whose expectimax values fall inside this indifference band are treated as
# equally good, and are then ordered by the outcome distribution that is already computed
# for them: lowest RESOLVED death probability first, then highest win probability, then
# (only as a mild tie-break) the better-explored candidate, and only then the expectimax
# value and the expected plan cost.  The band is deliberately narrow, so it can never accept
# a materially worse plan.  See risk_key for why unresolved mass is no longer treated as
# potential death.
#
# The value stays primary outside the band on purpose.  Terminal states are priced at +/-100
# inside heuristic(), so P(win) and P(death) are already reflected in the value; promoting
# them to the primary key would double-count terminal outcomes and discard the HP/item
# detail that separates one won chamber from another.  What the band adds is the part the
# value cannot express: two lines can share an expected value while carrying very different
# worst-case risk, and the exact-float tie-break used before almost never fired, so the
# probability report was displayed but never decided anything.
TIE_BAND_ABSOLUTE = 0.5
TIE_BAND_RELATIVE = 0.002

# Match cost_rank in native/graph.hpp. Round only the comparison so
# regrouping equivalent chance outcomes cannot break a tie by one ulp.
COST_DIGITS = 10
FULL_PASS_AUTO_NODES = 5000000


def risk_key(row, survival=0):
    """Order key for (action, score, cost, outcome) rows, highest-is-best.

    ``outcome`` is the (win, death, reload_alive, unresolved) tuple. The keys are, in order:

      1. ``death_lower`` -- the RESOLVED death mass. This is real risk: branches that were
         expanded and did die.
      2. ``survival``    -- 1 when this action was PROVEN to keep the player alive no matter
         what the dealer does (see Solver.survival_report). It sits immediately after the
         measured death mass and before the win mass: among actions that measured the same
         death, prefer the one that cannot kill us at all. It deliberately does NOT outrank
         ``death_lower``, so a real observed death is never outvoted by a proof.
      3. ``win``         -- the resolved win mass. Real benefit, and the only other quantity
         the search actually measured.
      4. ``unresolved``  -- how much of the candidate was never expanded. Used LAST among the
         distribution keys, and only ever as a mild preference for the better-understood line.
      5. expectimax value, then plan cost.

    The previous revision put ``death_lower + unresolved`` FIRST. That conflated risk with
    ignorance: because the unresolved mass is an artifact of which subtree the budget happened
    to expand, the ordering was decided by "which candidate we looked at more", not by the
    position. Example (4/4 HP + 1 cigarette, dealer holding only two
    inverters, 5 shells / 2 live): SHOOT:OPPONENT (win 0.690, unresolved 0.090) beat MAGNIFIER
    (win 0.710, unresolved 0.280) purely on the unresolved term, even though both had death=0
    and MAGNIFIER had the higher resolved win.

    Probabilities are quantised to 1e-6 (far below any meaningful difference, far above float
    noise). Ordering still matters when a search is cut off early: then every candidate can
    report win=0 / unresolved=1.0, all four distribution keys tie, and the comparison falls
    through to the expectimax value rather than silently promoting "spends fewer items" over a
    better-scoring action.
    """
    _action, score, cost, outcome = row
    win, dead, _reload, unknown = outcome
    return (-round(dead, 6), int(bool(survival)), round(win, 6), -round(unknown, 6),
            round(score, 8), -round(cost, COST_DIGITS))


class BoundedMap(dict):
    """Bounded cache with a hard entry cap, built on a plain dict.

    Writing past ``limit`` evicts the oldest surviving key, so the table keeps accepting new
    results instead of freezing.  The previous revision stopped inserting once the cap was
    reached and never evicted, so after 30,000 entries every later repeat re-expanded from
    scratch -- which is exactly what an extended-budget search (up to 5,000,000 nodes) does.

    Reads are a plain dict lookup with no bookkeeping at all.  That is deliberate: these keys
    are frozensets of tuples of frozen dataclasses, so one hash costs ~90ns, and an
    OrderedDict-based LRU that refreshed recency on read measured 2.3x a dict per read and
    slowed a completing search by ~40% while visiting exactly the same nodes.  Insertion order
    is the eviction order, which is the standard approximation for depth-first search.
    """

    def __init__(self, limit):
        super().__init__()
        self.limit = max(1, int(limit))
        self._oldest = deque()

    def __setitem__(self, key, value):
        if len(self) >= self.limit:
            # next(iter(dict)) has to skip all the previously deleted slots on
            # EVERY eviction. Take one ordered snapshot of key references at
            # saturation. Future insertions go after all remaining references,
            # overwrites never reorder the survivors, and reads stay plain dict
            # lookups. Refill once per limit evictions, not once per write.
            if not self._oldest:
                self._oldest = deque(self)
            oldest = self._oldest[0]
            # Preserve the former FIFO identity rule, including equal-but-distinct keys.
            if oldest is not key:
                self._oldest.popleft()
                dict.__delitem__(self, oldest)
        dict.__setitem__(self, key, value)

    def clear(self):
        self._oldest.clear()
        dict.clear(self)

    def __delitem__(self, key):
        self._oldest.clear()
        dict.__delitem__(self, key)

    def pop(self, key, *default):
        self._oldest.clear()
        return dict.pop(self, key, *default)

    def popitem(self):
        self._oldest.clear()
        return dict.popitem(self)

# Process-wide cache for the cross-reload lookahead; see BOUNDARY_CACHE_ENTRIES.
_BOUNDARY_VALUE_CACHE = BoundedMap(BOUNDARY_CACHE_ENTRIES)

def clear_boundary_cache():
    """Empty the shared lookahead cache (tests want a cold cache; the service never does)."""
    _BOUNDARY_VALUE_CACHE.clear()

def canonical(rows):
    # Fast path for the single-row bucket, which is what a collapsed information set produces for
    # almost every branch: the merge, the sum, the divide and the round below are then pure
    # overhead. round(p / p, 13) is exactly 1.0, so this is the same answer, not an approximation.
    # `type(rows) is list` because several callers pass a generator (from_request, search_group,
    # inert_actions) and len() on those would raise.
    if type(rows) is list and len(rows) == 1:
        p, s, m = rows[0]
        if p > 1e-14:
            return frozenset(((1.0, s, m),))
        raise ValueError('Empty probability support')
    combined = defaultdict(float)
    for p, s, m in rows:
        if p > 1e-14: combined[(s,m)] += p
    total = math.fsum(combined.values())
    if not total: raise ValueError('Empty probability support')
    if len(combined) == 1:
        s, m = next(iter(combined))
        return frozenset(((1.0, s, m),))
    # Keep the cache's 13-decimal grid, then restore unit mass. Even a
    # residual of 3e-13 can put two equal values on opposite sides of
    # a score rounding boundary and cause the longer plan to win.
    rounded = [(round(p / total, 13), s, m) for (s,m),p in combined.items()]
    mass = math.fsum(p for p,_,_ in rounded)
    return frozenset((p / mass, s, m) for p,s,m in rounded if p > 0.)

def visible(s):
    return (s.hp,s.max_hp,s.dealer_hp,s.dealer_max_hp,s.my_items,s.dealer_items,
        s.self_cuffed,s.dealer_cuffed,s.self_sawed,s.dealer_sawed,s.shells,
        s.player_turn,s.stage_won,s.player_dead,s.load_boundary,s.dealer_recovering,s.self_recovering)

# The one piece of a ComboState that `visible` leaves out.  Together with `visible` it is the
# whole state minus the belief support, which is exactly what has to be constant for the worlds
# of one information set to be the same state repeated.
def world_identity(s):
    return s.stage, s.group, s.load

def world_order(row):
    """Order hidden alternatives consistently across hash seeds and backends.

    A folded turn can reach an already solved descendant at different depths.
    The order in which exact values first become available must not depend on
    the interpreter's random ordering of a frozenset.
    """
    p, s, m = row
    return (s.beliefs, m.known_positions, -1 if m.known_shell is None else m.known_shell,
            m.target or '', m.using_medicine, m.using_handsaw,
            -1 if m.previous_scan_cigs_count is None else m.previous_scan_cigs_count,
            m.dealer_order, m.player_order, p)

def collapse_group(group):
    """Return ``group`` as ONE world holding the whole belief support, or None if that is wrong.

    WHY THIS IS ALLOWED.  ``from_request`` builds a public group as the product

        worlds = belief support  x  dealer-order hypotheses  x  phone masks

    with one world per sequence.  In the default configuration there is exactly one order
    hypothesis ('uniform') and one phone mask, so every world is the SAME state carrying a
    different single sequence -- while ``ComboState.beliefs`` was built to hold the whole support
    at once (``from_context`` fills it with ``normalize_beliefs(seqs)``, and
    ``planning._branch_current`` reads exactly the marginal ``len(filt)/total`` off it).

    Example (70 worlds, 8 shells, 8v8 items):
        distinct visible(state) over the 70 worlds = 1      every world has 1 sequence
        distinct DealerMemory object               = 1
        a player action: 70 transitions, 2 distinct (visible, observation) outcomes
        the dealer turn: 70 _action_cases / control_endpoints calls, 1 distinct result
    Collapsing the same position and re-running at the same 3000-node budget gave
        expanded 22.43 s   action=HANDSAW  score=25.43273  plan_cost=2.535  depth=4
        collapsed 6.94 s   action=HANDSAW  score=25.43273  plan_cost=2.535  depth=4
    i.e. 3.23x with every published number identical (tests/verify_world_collapse.py).

    WHY IT IS SOUND.  Every world has the SAME weight 1/N and the same memory, so the group's
    marginal over the current shell is ``|{i: seq_i[0]==shell}| / N`` -- which is precisely what
    ``_branch_current`` computes on the merged support.  ``_filter_current`` / ``_pop_current``
    then hand the same conditional support to the child, and every other rule
    (``apply_player_action``, ``memory_after_player_action``, the leaf heuristic) reads only
    ``visible`` fields plus that support.  Terminal values, ``heuristic``'s ``p_live`` term and
    the ``live``/``blank`` counts used by the death proof are all support-level quantities, so
    they come out the same either way.

    WHEN IT IS NOT ALLOWED (the function returns None, and today's expansion is kept):
      * more than one dealer-order hypothesis, or phone masks that give different worlds
        different private memory -- ``from_request`` sets ``known_positions`` from (mask, seq),
        so with any mask bit set the worlds really are different states;
      * unequal world weights (small-probability phone masks), which the merged support cannot
        express;
      * a world that already holds several sequences, or worlds whose visible state differs.
    """
    if len(group) < 2:
        return None
    memories = []
    sequences = []
    weight = None
    identity = None
    base = None
    for p, s, m in group:
        if len(s.beliefs) != 1:
            return None
        key = visible(s) + world_identity(s)
        if identity is None:
            identity, base = key, s
        elif key != identity:
            return None
        # Identity, not equality: one shared memory object is the statement being relied on.
        if not any(m is seen for seen in memories):
            if memories:
                return None
            memories.append(m)
        if weight is None:
            weight = p
        elif abs(p - weight) > 1e-12:
            return None
        sequences.append(s.beliefs[0])
    support = normalize_beliefs(sequences)
    if len(support) != len(sequences):
        return None                 # already degenerate; nothing to gain
    return canonical(((1.0, base.replace(beliefs=support), memories[0]),))

class BudgetExceeded(Exception): pass

# Identity sentinel for the per-solve leaf memo: a leaf value can legitimately be 0.0, so
# ``dict.get(...) is None`` would recompute it every time.
_LEAF_MISS = object()

class Solver:
    def __init__(self, mode='public', seconds=1.0, nodes=30000, extended=False):
        self.mode = mode
        self.engine = 'python'
        self.engine_note = ''
        self.native = None
        self.native_stats = {}
        self.exact_chamber = False
        self.exact_stats = {}
        self.tree_complete = False
        self.clear_after_win = False
        self.bank_on_win = False
        self.stage_index = None
        self.continuation = None
        self.filter_inert = True
        if not math.isfinite(float(seconds)):raise ValueError('Invalid time budget')
        self.seconds = min(3600.0 if extended else 10.0,max(.05,float(seconds)))
        self.max_nodes = min(40000000 if extended else 200000,max(100,int(nodes)))
        self.predictor = OriginalDealerComboPredictor()
        # Cache sizes scale with the node budget instead of being fixed constants. With the
        # old fixed caps an extended-budget search (up to 5,000,000 nodes) saturated a
        # 30,000-entry table after 0.6% of its work, then froze on those keys, while the
        # per-node cost/outcome maps grew without bound. Growth is capped at 4x so the
        # default budget keeps the footprint it had before.
        self.memo_limit = max(30000, min(120000, self.max_nodes // 3))
        self.transition_limit = max(15000, min(60000, self.max_nodes // 8))
        self.memo = BoundedMap(self.memo_limit)
        self.transitions = BoundedMap(self.transition_limit)
        # Per-solve memo for linear_heuristic; see the docstring there.
        self._leaf_memo = {}
        # Sibling of the leaf memo, but for whole terminal/boundary GROUPS; see value().
        # Kept separate so a leaf-value entry can never collide with a group entry.
        self.leaf_values = BoundedMap(self.memo_limit)
        self.nodes = 0
        self.hits = 0
        self.cutoffs = 0
        # group -> (value, cost, outcome, action|None); coalesced so the parallel tables
        # cannot evict independently of each other.
        self.exact = BoundedMap(self.memo_limit)
        self.deadline = float('inf')
        self.policy = BoundedMap(self.memo_limit)
        self.reserve_weight = 0.0
        # Set once per solve by _prove_no_death(). False means "not proven", which keeps the
        # old pessimistic death_upper; see probability_report.
        self.proven_safe = False
        # action_key -> True for root actions proven to keep a forced-survival strategy. Filled
        # by survival_report(); empty means "nothing proven", which changes no behaviour.
        self.survival = {}
        # Cost/coverage of that proof, for the diagnostics. Write-only.
        self.survival_stats = {}
        # group -> {action_key of inert spends}, so the check runs once per information set
        # instead of once per depth level.
        self.inert_cache = BoundedMap(self.memo_limit)
        # Set when the certain-win exit has already been deferred once for this solve; see
        # PROVEN_WIN_CONTINUE_WORK.
        self.proven_win_deferred = False
        self.item_value_model = DEFAULT_ITEM_VALUE_MODEL
        # Collapse the belief support out of the world product when the worlds are one state
        # repeated (see collapse_group). Purely a re-representation: it changes no number.
        self.collapse_worlds = DEFAULT_COLLAPSE_WORLDS
        self.defer_option_model = DEFAULT_DEFER_OPTION_MODEL
        self.reload_deal_model = DEFAULT_RELOAD_DEAL_MODEL
        self.dealer_turn_model = DEFAULT_DEALER_TURN_MODEL
        self.dealer_order_model = DEFAULT_DEALER_ORDER_MODEL
        self.dealer_skip_model = DEFAULT_DEALER_SKIP_MODEL
        self.front_prefix_cap = None
        self.fold_actions = FOLD_MAX_ACTIONS
        self.folded_turns = 0
        # Star1 chance-node pruning; see STAR_PRUNING_MODELS. 'dry' counts what 'on' would
        # prune without changing a single returned number, so the headroom can be measured
        # before the behaviour change is measured.
        self.star_pruning = DEFAULT_STAR_PRUNING
        # Sequence the candidates at a max node by what the previous layer thought of them.
        # Independent of the bound, and OFF by default: with no truncation it cannot change a
        # single value (every candidate is evaluated either way), so its only effect is to
        # change WHICH subtrees are cached first -- i.e. it only re-rolls the truncation
        # lottery. It exists because the bound in q() needs a strong `best` early.
        self.star_order = False
        self.star_prunes = 0
        self.star_pruned_mass = 0.0
        # Root actions the last completed layer did not search at all (see root_trial).
        self.star_root_pruned = set()
        # Exit iterative deepening once every root candidate's value is provably depth
        # independent; see root_settled. SOUND but VACUOUS on the recorded corpus: measured on
        # 12 positions at 40000 nodes it fired 0 times, because whenever the condition holds the
        # `cutoffs == before` exit has already stopped the loop at the same depth. Off by
        # default (the check costs a branch() per candidate per layer and buys nothing); kept
        # because the negative result is worth more than the four lines it costs.
        self.stop_when_root_settled = False
        self.settled_depth = 0
        # Stop once no layer has improved the best score for this long; 0 = off. See STALL_EPS.
        self.stall_seconds = 0.0
        self.stall_best = None
        self.stall_since = 0.0
        self.stall_hits = 0
        # Chance children that were offered to the sum with probability 0 (they cost a full
        # subtree and contribute nothing); counted for the same reason.
        self.star_zero_children = 0
        self.star_order_hits = 0
        self.star_order_misses = 0
        # Stop deepening once the candidate that would be recommended is a certain, fully
        # resolved win. See Solver.certain_win and the loop in solve().
        self.stop_when_proven_win = True
        # Write-only side channel for PlanCache and diagnostics. Only these three are ever
        # read back, and only after a search has finished, so bounding them is safe.
        self.q_costs = BoundedMap(self.memo_limit)
        self.cancelled = lambda: False
        self.q_outcomes = BoundedMap(self.memo_limit)
        self.branch_observations = BoundedMap(self.transition_limit)
        # Hash-consing table for information sets; see _intern().
        self.groups = BoundedMap(self.memo_limit)
        self.world_transitions = 0
        self.branch_cache_hits = 0
        self.stop_reason = None
        self.on_iteration = lambda row: None
        self.q_values = BoundedMap(self.memo_limit)
        self.preview_entries = []
        # Cross-reload lookahead (README 13.2). Each distinct boundary state costs one inner
        # search, so the cache and the total-work guard are part of the feature, not extras.
        self.boundary_lookahead = DEFAULT_BOUNDARY_LOOKAHEAD
        self.boundary_nodes = BOUNDARY_NODES
        self.boundary_seconds = BOUNDARY_SECONDS
        self.boundary_total_nodes = BOUNDARY_TOTAL_NODES
        self.boundary_keys = set()
        self.boundary_hits = 0
        self.boundary_misses = 0
        self.boundary_starved = 0
        self.boundary_spent = 0
        self.depth_allowance = 20

    def use_continuation(self):
        """Use the public probability target at cutoffs and at boundaries."""
        if (self.mode!='public' or self.stage_index not in (1,2,3)
                or self.dealer_order_model!='uniform' or self.boundary_lookahead!='off'):
            raise ValueError('Continuation model requires a public stage and uniform order')
        from continuation import load
        self.continuation = load()
        self.native_model = self.continuation.model
        # A win that carries items is only an intermediate event.
        if not (self.clear_after_win or self.bank_on_win):
            self.stop_when_proven_win = False

    def check(self):
        reason=('cancelled' if self.cancelled() else 'node_limit' if self.nodes>=self.max_nodes else 'time_limit' if time.perf_counter()>=self.deadline else None)
        if reason:
            self.stop_reason=reason
            raise BudgetExceeded

    @staticmethod
    def outcome(s):
        if s.player_dead or s.hp<=0:return (0.,1.,0.,0.)
        if s.stage_won or s.dealer_hp<=0:return (1.,0.,0.,0.)
        if s.load_boundary or not s.shells:return (0.,0.,1.,0.)
        return (0.,0.,0.,1.)

    def probability_report(self, values, action=None, use_proof=True):
        """Outcome distribution for one candidate, plus an honest death bracket.

        `death_lower` is the RESOLVED death mass: every expanded branch that actually died.
        `unresolved` is IGNORANCE: the mass the budget never expanded. The two are different
        quantities and are reported separately; `death_upper` is their pessimistic sum and is
        only meaningful as "how much could still be hiding here".

        That bracketing used to be the whole story, so a truncated search reported a large
        `death_upper` even in positions where death is impossible -- for example
        (4/4 HP + 1 cigarette against a dealer holding nothing but two
        inverters, 5-shell chamber, 2 live): every candidate reported death=0.0 with
        death_upper 0.09-0.40, and the recommended action's 0.09 was pure unresolved mass.

        `proven_safe` closes that hole when the player cannot die AT ALL (solver/death_proof.py,
        arbitrary play, only voluntary suicide excluded). `survival` closes the much more common
        case where the player can die only by giving up: it records the root actions that keep a
        strategy surviving against every dealer branch, so following the advice cannot kill him.
        `action` selects the per-action proof; without it only the position-wide one applies.

        The two are PROOFS, not heuristics, and they are labelled differently on purpose:
        'proven_impossible' is the stronger claim.
        """
        win,dead,reload,unknown=values
        # A strategy that guarantees survival may use a DIFFERENT continuation
        # from the value-maximizing policy. Never zero a positive observed loss,
        # or project a root proof onto a later node of a cached plan.
        safe=bool(use_proof and self.proven_safe and not dead)
        force=bool(use_proof and self.survival_flag(action))
        policy_upper=max(dead,min(1.,dead+unknown))
        if safe:
            basis='proven_impossible'
        elif force and not dead:
           
            basis='can_force_survival'
        elif unknown<=1e-9:
            # Nothing was left unexamined, so the bound is just the measured death mass --
            # an exact number rather than a pessimistic sum. Reporting 'unresolved_mass' here
            # read as "not proven" on a search that had in fact finished; for example
            # (3/3 HP, 3 live of 7, no saw/inverter anywhere), where the
            # service timed out at 86.6% unresolved and the current code resolves the whole
            # chamber at depth 13 in 13.4 s with unresolved exactly 0.
            basis='search_complete'
        else:
            basis='unresolved_mass'
        return {'win_before_reload':win,'death_before_reload':dead,'reload_alive':reload,
            'unresolved':unknown,'death_lower':dead,
            'death_upper':0.0 if (safe or (force and not dead)) else policy_upper,
            'policy_death_upper':policy_upper,'survival_exists':force or safe,
            # Where the upper bound comes from. Anything reading death_upper should read this
            # too: 'proven_impossible' means the bound is a theorem about ANY play,
            # 'can_force_survival' means it holds as long as the advice is followed,
            # 'search_complete' means it is the exact measured mass, 'unresolved_mass' means it
            # is partly ignorance.
            'death_upper_basis':basis,
            'scope':'current chamber, chosen heuristic continuation, retained model hypotheses'}

    def _prove_no_death(self, group):
        """True only when the player provably cannot die inside the current chamber.

        Fail-closed: no group, a terminal/boundary state, an unsupported belief set or any
        exception from the verifier all return False, which leaves the old pessimistic bound
        in place. Never raise out of here -- this runs on the hot path of every solve.
        """
        try:
            if not group: return False
            _p,state,_m = next(iter(group))
            if state.player_dead or state.stage_won or state.load_boundary or not state.shells:
                return False
            reachable = prove_no_death(
                hp=state.hp, max_hp=state.max_hp, dealer_hp=state.dealer_hp,
                my_items=state.my_items, dealer_items=state.dealer_items,
                beliefs=tuple(seq for _p,s,_m in group for seq in s.beliefs),
                self_cuffed=state.self_cuffed,
                dealer_cuffed=state.dealer_cuffed,
                # One barrel, one sawed flag: whoever armed it, the next shot is doubled.
                sawed=bool(state.self_sawed or state.dealer_sawed),
                should_stop=(None if self is None else
                             lambda:self.cancelled() or time.perf_counter()>=self.deadline),
                player_turn=bool(state.player_turn))
        except Exception:
            return False
        return reachable is False

    def _bounded_reachability(self, group, allowance):
        # This optional diagnostic must never use the whole search budget,
        # even in Python fallback mode. Timing out proves nothing.
        deadline = self.deadline
        self.deadline = min(deadline, time.perf_counter()+allowance)
        try:
            return self._prove_no_death(group)
        finally:
            self.deadline = deadline

    # ------------------------------------------------------------------------------------
    # The DUAL question: can the player FORCE survival?
    #
    # `_prove_no_death` above asks "is there ANY legal line that reaches 0 HP", with the player
    # cooperating (only voluntary suicide excluded). That is the wrong question for the number
    # the panel shows. The reported death probability is about the player FOLLOWING the advice,
    # and a player who follows advice does not throw his own turns away -- whereas the
    # existential verifier happily passes with blanks until the dealer has shot him dead.
    #
    # So in the very common shape "the dealer's whole magazine cannot out-damage my HP plus my
    # cigarettes", the existential answer is still "reachable", and it proves nothing exactly
    # where a zero is expected. Example (7 shells / 3
    # live, 3/3 HP, dealer holding no saw/inverter/adrenaline so at most 1 damage per shot):
    # the panel showed death_upper 0.4616 while the true answer under "I intend to live" is 0.
    #
    # This asks the dual question over INFORMATION SETS, because the player does not know the
    # shell order and must commit to one action per information set:
    #   * player to move: ONE action for the whole group; survives if ANY action leads to
    #     branches that all survive (he never picks the self-harming action, by construction);
    #   * dealer to move: EVERY branch must survive (the dealer plays whatever is worst);
    #   * a set where somebody is already dead fails; a set where everyone has won or hit the
    #     reload boundary survives -- both end this chamber with the player alive.
    #
    # Scope: the dealer's branches are the ones THIS MODEL produces (the same graph the
    # probabilities come from), so with dealer_turn_model='folded' this means "every endpoint
    # of the modelled dealer". That matches death_upper, which is model-relative too.
    #
    # Fail-closed: a node/time cap or any exception means "not proven", never "safe".
    FORCE_SURVIVE_NODES = 250000
    FORCE_SURVIVE_SECONDS = 4.0
    # Never spend more than this share of the search's own budget on the proof, so a tiny
    # request stays tiny instead of being dominated by a diagnostic.
    FORCE_SURVIVE_SHARE = 0.25
    FORCE_SURVIVE_FLOOR = 0.5

    def _chamber_outcome(self, group):
        """True = this set survives the chamber, False = someone is already dead, None = open."""
        states = [s for _p, s, _m in group]
        if any(s.player_dead or s.hp <= 0 for s in states):
            return False
        if all(s.stage_won or s.dealer_hp <= 0 or s.load_boundary or not s.shells
               for s in states):
            return True
        return None

    def survival_report(self, group, actions=None):
        """{action_key: True} for the root actions that keep a forced-survival strategy.

        One shared memo across all actions, so this costs one proof rather than one per action.
        Returns an empty dict when nothing could be proven.
        """
        if not group:
            return {}
        actions = list(actions if actions is not None else self.actions(group))
        if not actions:
            return {}
        memo = {}
        budget = [0]
        # The client waits `seconds + 15` (mod/overlay.gd:480), so this extra wall time has room;
        # measured against the live corpus, 795 of ~980 requests are 120 s, where 4 s is 3.3%.
        allowed = max(self.FORCE_SURVIVE_FLOOR,
                      min(self.FORCE_SURVIVE_SECONDS, self.FORCE_SURVIVE_SHARE * self.seconds))
        started = time.perf_counter()
        deadline = started + allowed
        # `stop_reason` is saved and restored too: `branch()` inside visit() calls check(), so a
        # proof that runs out of ITS OWN budget used to leave the solver's stop_reason set to
        # 'time_limit' -- and that is what solve() then published, on a search that had finished
        # cleanly seconds earlier. Measured on recorded 120 s requests: searches that completed
        # at 1.2 s and spent ~4 s on this proof reported stop_reason=time_limit. The panel and
        # every benchmark read that field to tell "we ran out of budget" from "we are done".
        saved = (self.deadline, self.max_nodes, self.cancelled, self.stop_reason)
        # Use an independent budget, retaining the requesting client's cancellation.
        self.deadline = deadline
        self.max_nodes = max(self.max_nodes, self.nodes) + self.FORCE_SURVIVE_NODES
        def visit(current):
            if current in memo:
                return memo[current]
            budget[0] += 1
            if self.cancelled() or budget[0] > self.FORCE_SURVIVE_NODES or time.perf_counter() > deadline:
                raise BudgetExceeded
            settled = self._chamber_outcome(current)
            if settled is not None:
                memo[current] = settled
                return settled
            if next(iter(current))[1].player_turn:
                answer = False
                for action in legal_player_actions(next(iter(current))[1]):
                    if all(visit(child) for _p, child in self.branch(current, action)):
                        answer = True
                        break
            else:
                answer = all(visit(child) for _p, child in self.branch(current, None))
            memo[current] = answer
            return answer

        try:
            keeps = {}
            for action in actions:
                branches = self.branch(group, action)
                keeps[action_key(action)] = bool(branches) and all(
                    visit(child) for _p, child in branches)
        except Exception:
            self.survival_stats = {'proven': 0, 'actions': len(actions), 'nodes': budget[0],
                                   'seconds': round(time.perf_counter() - started, 3),
                                   'budget': round(allowed, 3), 'complete': False}
            return {}
        finally:
            self.deadline, self.max_nodes, self.cancelled, self.stop_reason = saved
        self.survival_stats = {'proven': sum(1 for v in keeps.values() if v),
                               'actions': len(actions), 'nodes': budget[0],
                               'seconds': round(time.perf_counter() - started, 3),
                               'budget': round(allowed, 3), 'complete': True}
        return keeps

    def survival_flag(self, action):
        """1 when this action was PROVEN to keep the player alive, else 0."""
        return 1 if (action is not None and self.survival.get(action_key(action))) else 0

    # Items that can POSSIBLY be a no-op, with a cheap precondition. The precondition is only an
    # optimisation: when it says "possible" the exact group comparison below still decides, so a
    # wrong precondition can only cost time, never a wrong verdict. Everything else cannot be a
    # no-op at all -- beer pops a shell, the inverter rewrites the beliefs, medicine has two
    # distinct branches, adrenaline-with-steal moves dealer items.
    INERT_CHECKABLE = ('CIGARETTE', 'MAGNIFIER', 'HANDCUFFS', 'HANDSAW', 'BURNER_PHONE')

    @staticmethod
    def _inert_possible(group, item):
        """Cheap "could this be a no-op?" test. False only when the effect definitely applies."""
        first = next(iter(group))[1]
        if item == 'CIGARETTE':
            # hp/max_hp are public, so one representative decides it.
            return first.hp >= first.max_hp
        if item == 'MAGNIFIER':
            # "The current shell is known" means the SUPPORT agrees, not that one world's belief
            # set is a singleton -- from_request gives every world exactly one sequence, and
            # collapse_group puts the whole support in one state.  Walking (world, sequence)
            # pairs reads the same set either way.
            return len({seq[0] for _p, s, _m in group for seq in s.beliefs if seq}) == 1
        if item == 'HANDCUFFS':
            return bool(first.dealer_cuffed)
        if item == 'HANDSAW':
            return bool(first.self_sawed)
        return True                       # BURNER_PHONE: no cheap test, check it properly

    def inert_actions(self, group, actions=None):
        """Root actions that spend an item without changing anything at all.

        A "use" whose every branch leaves the public state identical to "the same position with
        that one item removed" is a pure waste: whatever it could add is already in the belief set
        (or the effect is already active), so the only thing that changes is that you no longer
        hold the item. Spending it is therefore WEAKLY DOMINATED -- do anything else first and you
        reach the same public state with one more item in hand -- so it must not be offered as
        advice, even though its expectimax value legitimately ties the position's own value.

        Example (8 shells / 4 live, the player holding TWO magnifying glasses,
        the current shell already known live from the first one): the second magnifier was a
        no-op, yet q(MAGNIFIER) came back at exactly the position's own value (26.239204545,
        tied with HANDSAW to the 16th digit of plan_cost) because a spare magnifier measured as
        worth exactly 0.0 in that state -- value(position) == value(position without it) ==
        26.239204545, and asking for that reduced position standalone also returned 26.239200.
        Indifferent, plus a favourable action order, is how a wasted item gets recommended.

        The same shape covers the burner phone when every slot it could reveal is already known,
        cigarettes at full HP, a second handsaw, and handcuffs on an already-cuffed dealer.

        Conservative on purpose: it fires only on EXACT equality between the branches and the
        item-removed group. Several distinct branches (medicine's 50/50), a non-item action, a
        steal, or any failure leaves the action alone.
        """
        if not self.filter_inert:
            return set()
        actions = list(actions if actions is not None else self.actions(group))
        if not group or not actions:
            return set()
        first = next(iter(group))[1]
        held = {name for name, count in first.my_items if count > 0}
        inert = set()
        for action in actions:
            if action.get('type') != 'USE_ITEM' or action.get('steal'):
                continue
            item = action.get('item')
            if not item or item not in held or item not in self.INERT_CHECKABLE:
                continue
            if not self._inert_possible(group, item):
                continue
            try:
                spent = canonical(
                    (p, s.replace(my_items=bag_change(s.my_items, item, -1)), m)
                    for p, s, m in group)
                branches = self.branch(group, action)
            except Exception:
                continue        # never drop an action because a check failed
            if branches and all(child == spent for _p, child in branches):
                inert.add(action_key(action))
        return inert

    def offered_actions(self, group, acts=None):
        """`actions(group)` minus the provably inert spends, cached per group.

        Applied inside the recursion as well as at the root: the ROOT filter alone still let a
        no-op item win a tie at an interior node, which put it back into the published plan chain
        (an example plan still read
        HANDSAW -> MAGNIFIER -> SHOOT:OPPONENT after the root-only version). The plan is what the
        auto-executor follows, so filtering only the headline action does not fix the waste.
        """
        acts = list(acts if acts is not None else self.actions(group))
        if len(acts) < 2:
            return acts
        inert = self.inert_cache.get(group)
        if inert is None:
            inert = self.inert_actions(group, acts)
            self.inert_cache[group] = inert
        if inert and len(inert) < len(acts):
            return [a for a in acts if action_key(a) not in inert]
        return acts

    def belief_report(self, group):
        """Summarise what the MODEL believes, for the replay and for later audits.

        Nothing in the search reads this back. It exists because a recorded game otherwise cannot
        answer the only question that matters after a loss: was the model's belief support right,
        how sure was it about the current shell, and what did it think the dealer knew? Written to
        `replays/*.jsonl` with every suggestion (see mod/overlay.gd, which also records the true
        chamber under a separate `truth` record that the service never sees).
        """
        rows=[(p,s,m) for p,s,m in group if s.beliefs and s.beliefs[0]]
        if not rows: return {'worlds':len(group),'scope':'public belief support used by this search'}
        # Walk (world, sequence, weight) instead of (world, sequence): a world carrying N
        # sequences contributes N hypotheses of weight p/N, so this reads the same numbers
        # whether the group is expanded (one sequence per world, p/N = p) or collapsed
        # (one world holding the whole support).  See collapse_group.
        pairs=[(p/len(s.beliefs),seq) for p,s,_m in rows for seq in s.beliefs if seq]
        if not pairs: return {'worlds':len(group),'scope':'public belief support used by this search'}
        length=max(len(seq) for _w,seq in pairs)
        p_live=math.fsum(w for w,seq in pairs if seq[0]==LIVE)
        certain=[]
        for i in range(length):
            values={seq[i] for _w,seq in pairs if i<len(seq)}
            if len(values)==1: certain.append([i,next(iter(values))])
        # What the model is certain the DEALER knows: the intersection over worlds of its private
        # memory. Phone uses the player can see expand this into a distribution (overlay's
        # dealer_phone_masks), so a non-empty list here means "sure", not "maybe".
        known=None
        for _p,_s,memory in rows:
            positions={tuple(x) for x in (getattr(memory,'known_positions',()) or ())}
            known=positions if known is None else (known & positions)
        return {'worlds':len(pairs),'current_shell_live_probability':round(p_live,6),
            'positions_certain':certain,
            'dealer_known_positions':sorted([list(x) for x in (known or ())]),
            'scope':'public belief support used by this search'}

    def item_points(self, bag, unit):
        """Heuristic points for an item bag.

        'typed' values each item by its type and rescales the table so the mean across the
        nine types is exactly ``unit``; 'flat' is the old count-times-unit behaviour.

        An unrecognised item falls back to the mean, i.e. to exactly the old flat weight,
        rather than to zero. Silently valuing an unknown item at nothing would be a much
        worse failure than over- or under-valuing it.

        Memoised on (bag, unit, model): a pure function of a bag of at most nine pairs, called
        153 k times in a 4-position profile but built from a very small set of distinct bags.
        """
        return _item_points_cached(bag, unit, self.item_value_model)

    def medicine_hold_adjustment(self, s):
        """What to add on top of the face value the item term already counted for a held medicine.

        The typed table gives every item a face value, which is a decent proxy for "an item you
        can still put to use". Expired medicine is the exception. When no reachable use helps --
        either the heal is entirely capped by max_hp, or the best reachable health is 1, where
        the failure branch kills -- the item is dead weight, and crediting it with its face value
        makes HOLDING junk look like an asset.

        Example (2/2 HP, so max_hp is 2 and the +2 heal is fully
        capped): the face value 0.44 pushed a
        held medicine to 1.44 against a freed slot worth 1.10, so "eat it to free a slot" could
        never win -- while eating it in a round the player has already won costs no health at all.

        Returns a DELTA, not an absolute value, and is exactly 0.0 when no medicine is held --
        the item term already counted 0 in that case and subtracting the face value again would
        silently reprice every position in the game.
        """
        if not bag_count(s.my_items, EXPIRED_MEDICINE): return 0.0
        face = self.item_points(((EXPIRED_MEDICINE, 1),), PLAYER_ITEM_UNIT)
        option = self.held_medicine_option(s)
        if option > face: return option - face     # a live option is worth more than the face
        if option <= 0.0: return -face             # no beneficial use left: not an asset
        return 0.0                                 # otherwise the face value stands

    def held_medicine_option(self, s):
        """Points the best still-reachable use of a held expired medicine is worth.

        The same branch model planning._apply_effective_item uses, priced with this solver's
        own HP unit, and evaluated at the best health the player can still be at when the
        medicine is taken: the heal is worth having only while part of it is not capped, and
        health only falls, so the best remaining use is at min(hp, max_hp - heal). Reading it
        off the CURRENT health instead would make the hold value depend on hp twice, which
        quietly flattens the marginal value of a hit point.

        Zero whenever that option is worthless: the item is not held, the player is not in a
        position to act, or the best reachable use is at 1 HP, where the failure branch kills
        (DeathManager.MedicineDeath kills exactly at 0) or the heal is fully capped.
        """
        if not bag_count(s.my_items, EXPIRED_MEDICINE): return 0.0
        if s.player_dead or s.stage_won or s.hp <= 0: return 0.0
        best = min(s.hp, s.max_hp - MEDICINE_HEAL)
        if best <= MEDICINE_FAIL_DAMAGE: return 0.0
        healed = min(s.max_hp, best + MEDICINE_HEAL) - best
        return max(0.0, PLAYER_HP_UNIT * (MEDICINE_SUCCESS_PROB * healed
            - (1.0 - MEDICINE_SUCCESS_PROB) * MEDICINE_FAIL_DAMAGE))

    def boundary_inner_request(self, s):
        """The inner request for one boundary state: the real health and items, a representative
        magazine, no cuffs/saw/recovery (the reload clears them) and the player to move (the
        player acts first after every recorded load, 3813 of 3813)."""
        maximum = max(s.max_hp, s.dealer_max_hp, s.hp, s.dealer_hp)
        public = {'hp': s.hp, 'max_hp': maximum, 'dealer_hp': s.dealer_hp,
            'items': [item for item, count in s.my_items for _ in range(count)],
            'dealer_items': [item for item, count in s.dealer_items for _ in range(count)]}
        return representative_magazine_request(public, nodes=self.boundary_nodes,
            seconds=self.boundary_seconds, max_depth=self.depth_allowance,
            dealer_order_model=self.dealer_order_model,
            reserve_weight=self.reserve_weight or None,
            item_value_model=self.item_value_model, defer_option_model=self.defer_option_model,
            reload_deal_model=self.reload_deal_model, dealer_turn_model=self.dealer_turn_model,
            dealer_skip_model=self.dealer_skip_model, front_cap=self.front_prefix_cap,
            fold_actions=self.fold_actions, optimize_proven_win=self.stop_when_proven_win)

    def boundary_cache_key(self, s):
        """Identify an inner search: the boundary state plus every setting that can change it.

        Two runs that reach the same boundary state with the same model must get the same number
        back, so the key has to carry the model, not just the state; and a key that omitted a
        setting would serve one model's answer to another.
        """
        return (self.item_value_model, self.defer_option_model, self.reload_deal_model,
            self.dealer_turn_model, self.dealer_skip_model, self.dealer_order_model,
            self.front_prefix_cap, self.fold_actions, self.stop_when_proven_win,
            round(self.reserve_weight, 6), self.boundary_nodes, self.depth_allowance,
            s.hp, s.dealer_hp, s.max_hp, s.my_items, s.dealer_items)

    def boundary_value(self, s):
        """Score a finished chamber by playing one representative magazine from it.

        Cached process-wide on boundary_cache_key because the same boundary state is reached by
        many paths (3.61 evaluations per distinct key measured within one search) and returns on
        later decisions of the same game. BOUNDARY_TOTAL_NODES caps what one search may spend, so
        a wide search cannot silently multiply the wall clock; anything not served by the cache
        past that cap keeps the linear formula and is counted in boundary_starved.

        Falls back to linear_heuristic for anything that must not trigger an inner search: a
        cancelled request, or a search that has spent its lookahead budget. The shortfall is
        counted, never silently ignored -- a starved leaf and a lookahead leaf carry the same
        score units, so mixing them is arithmetically safe but has to be visible to whoever reads
        the A/B.
        """
        key = self.boundary_cache_key(s)
        cached = _BOUNDARY_VALUE_CACHE.get(key)
        if cached is not None:
            self.boundary_hits += 1
            return cached
        self.boundary_keys.add(key[12:])
        if (self.cancelled() or self.boundary_spent >= self.boundary_total_nodes
                or time.perf_counter() > self.deadline - BOUNDARY_TIME_SHARE*self.seconds):
            self.boundary_starved += 1
            return self.linear_heuristic(s)
        self.boundary_misses += 1
        inner, group = from_request(self.boundary_inner_request(s))
        result = inner.solve(group, self.depth_allowance)
        self.boundary_spent += int(result.get('nodes', 0))
        # Clamp like the linear formula does: a boundary is not a terminal, so its value must
        # stay inside the same band even when the inner magazine happens to be a forced win.
        value = max(-90.0, min(90.0, float(result.get('score', 0.0))))
        _BOUNDARY_VALUE_CACHE[key] = value
        return value

    def round_win_residue(self, s):
        """Health rerolls at a win. Both inventories clear after stages 1 and 2.

        After stage 3 they carry into the next group, including slot pressure.
        Old clients lack stage information and retain the legacy scoring rule.
        Ordinary reloads are valued separately in linear_heuristic.
        """
        if self.clear_after_win or self.bank_on_win:
            return 0.0
        value = self.item_points(s.my_items, PLAYER_ITEM_UNIT) \
            + self.reserve_weight*s.my_item_count
        if self.defer_option_model == 'option':
            value += self.medicine_hold_adjustment(s)
        value -= self.item_points(s.dealer_items, DEALER_ITEM_UNIT)
        if self.reload_deal_model == 'expected':
            # The next deal is throttled by free slots exactly as at an ordinary boundary.
            mine = expected_dealt_items(s.my_item_count) - UNCAPPED_DEAL
            theirs = expected_dealt_items(s.dealer_item_count) - UNCAPPED_DEAL
            value += (PLAYER_ITEM_UNIT + self.reserve_weight)*mine
            value -= DEALER_ITEM_UNIT*theirs
        # Clamped so a win stays strictly above anything a non-terminal leaf can reach: the
        # linear leaf is clamped to +-90, so the floor here (-9) keeps 100 + residue > 90 even
        # when the win leaves an empty hand against a full dealer grid. The ceiling only stops
        # an absurd carry-over from swamping the scale.
        return max(-9.0, min(30.0, value))

    def free_premove_gain(self, s, item):
        """Score gain from spending ``item`` now inside a line that wins this round for certain.

        The round is won either way, health resets and the chamber is consumed, so the ONLY thing
        that differs is round_win_residue -- which makes this a static function of the item bag:

          - the item itself is spent                      (minus its value and the reserve bonus)
          - one more slot stays free for the next deal    (plus the slot-pressure term)
          - a dead medicine stops being dead weight       (plus the face value withdrawn above)

        Returns a DELTA in the same points as the heuristic. Positive means the free pre-move is
        worth taking before the winning shot.
        """
        before = self.round_win_residue(s)
        after = self.round_win_residue(
            s.replace(my_items=bag_change(s.my_items, item, -1)))
        return after - before

    def certain_win_free_premove(self, action, group):
        """Is there an item whose use, before this certain winning shot, leaves a better position?

        Only called once the recommendation is already a proven win, so the only question left is
        what the win leaves behind. See COMMUTING_ITEMS for which items may commute with the shot
        and why the rest may not. Fails closed: any problem returns False, which keeps the old
        behaviour of stopping immediately.
        """
        try:
            if (action or {}).get('type') != 'SHOOT': return False
            _p, s, _m = next(iter(group))
            for item in COMMUTING_ITEMS:
                if not bag_count(s.my_items, item): continue
                # At 1 HP the failure branch is fatal, so the win would stop being certain.
                if item == EXPIRED_MEDICINE and s.hp - MEDICINE_FAIL_DAMAGE <= 0: continue
                if self.free_premove_gain(s, item) > 1e-9: return True
        except Exception:
            return False
        return False

    def _extra_layer_is_affordable(self, layer_seconds):
        """One more iterative-deepening layer, only if the last one was cheap next to the budget."""
        slack = max(PROVEN_WIN_EXTRA_LAYER_FLOOR,
                    PROVEN_WIN_EXTRA_LAYER_FRACTION * max(0.0, self.seconds))
        return layer_seconds <= slack

    def heuristic(self, s):
        if s.player_dead or s.hp <= 0: return -100.0
        if s.stage_won or s.dealer_hp <= 0: return 100.0 + self.round_win_residue(s)
        if self.boundary_lookahead == 'sample' and (s.load_boundary or not s.shells):
            # The chamber is over: ask a small search on a representative magazine what this
            # position is actually worth, instead of pricing it linearly. See the note above
            # BOUNDARY_LOOKAHEAD_MODELS for why the linear formula cannot see the trade.
            return self.boundary_value(s)
        return self.linear_heuristic(s)

    def linear_heuristic(self, s):
        """The leaf formula the search has always used; also the lookahead's own frontier.

        Terminal states are handled by heuristic() before this is reached, but the body keeps
        working for them so the starved path can call it on any boundary state.

        Memoised per solve. Every input is either a field of ``s`` or a setting fixed for the
        whole solve (item_value_model, reserve_weight, defer_option_model, reload_deal_model),
        so within one Solver the result is a pure function of the state -- and the same leaf
        state is reached from many parents. The cache dies with the Solver, so a long-running
        service cannot accumulate it.
        """
        memo = self._leaf_memo
        hit = memo.get(s, _LEAF_MISS)
        if hit is not _LEAF_MISS:
            return hit
        value = PLAYER_HP_UNIT*s.hp - DEALER_HP_UNIT*s.dealer_hp
        # reserve_weight stays a FLAT per-item bonus on top of the typed value, which is what
        # it meant when every item was worth the same.
        value += self.item_points(s.my_items, PLAYER_ITEM_UNIT) + self.reserve_weight*sum(c for _,c in s.my_items)
        if self.defer_option_model == 'option':
            # A held gamble item is worth its future use, not just its face value, so top the
            # item term up to the option value -- and down to nothing when there is no use left.
            # See medicine_hold_adjustment.
            value += self.medicine_hold_adjustment(s)
        value -= self.item_points(s.dealer_items, DEALER_ITEM_UNIT)
        if self.reload_deal_model == 'expected' and (s.load_boundary or not s.shells):
            # The chamber is over and both sides are about to be dealt again. Only the throttled
            # part of that deal depends on the state; see RELOAD_DEAL_MODELS.
            mine = expected_dealt_items(s.my_item_count) - UNCAPPED_DEAL
            theirs = expected_dealt_items(s.dealer_item_count) - UNCAPPED_DEAL
            value += (PLAYER_ITEM_UNIT + self.reserve_weight)*mine
            value -= DEALER_ITEM_UNIT*theirs
        value += 5*s.dealer_cuffed-5*s.self_cuffed
        if not s.player_turn: value -= 6*s.p_live
        result = max(-90.0,min(90.0,value))
        if len(memo) < self.memo_limit:
            memo[s] = result
        return result

    def _intern(self, group):
        """Hash-cons an information set so structurally equal groups share one object.

        The cache keys here are frozensets of frozen dataclasses. Hashing one costs O(worlds)
        but is cached on the object, so the expensive part is equality: canonical() builds a
        NEW frozenset every time, and every cache lookup whose stored key is equal-but-distinct
        then runs a full deep comparison over every world. Measured on a 2560-world group, a
        lookup cost 81us that way against 0.06us once the objects are shared -- and the profiles
        show dataclass __eq__ as the single largest cost in a public-mode search.
        Identity is also what dict lookup short-circuits on, so interning removes the deep
        comparison rather than merely making it rarer.
        """
        found=self.groups.get(group)
        if found is not None:return found
        self.groups[group]=group
        return group

    def actions(self, group):
        first = next(iter(group))[1]
        return legal_player_actions(first)

    @staticmethod
    def search_group(group):
        # Player item order cannot affect this chamber once dealer has no adrenaline.
        # Project ONLY the search copy; the persistent tracker retains future orders.
        first=next(iter(group))[1]
        # Every world in a bucket shares visible(ns), so dealer items are uniform across the
        # group and this test is decided once rather than per world.
        if any(i=='ADRENALINE' and c for i,c in first.dealer_items):
            return group
        if not any(m.player_order for _,_,m in group):
            # Already projected. Returning the input skips a whole second canonical() pass,
            # which also re-rounded every probability and so defeated the caches.
            return group
        return canonical((p,s,m.replace(player_order=())) for p,s,m in group)

    def _foldable(self, s, m):
        """Whether this world's dealer turn is cheap enough to fold in one go."""
        if s.shells > FOLD_MAX_SHELLS: return False
        if s.dealer_item_count > FOLD_MAX_DEALER_ITEMS: return False
        return True

    def branch(self, group, action):
        cache_key=(group, action_key(action) if action else None)
        if cache_key in self.transitions:
            self.branch_cache_hits+=1
            return self.transitions[cache_key]
        buckets=defaultdict(list)
        for w,s,m in (sorted(group, key=world_order) if len(group)>1 else group):
            self.check()
            if action:
                raw = [(t.probability,t.state,memory_after_player_action(m,action,t.observation),t.observation)
                       for t in apply_player_action(s,action)]
            else:
                raw=[]
                if self.dealer_turn_model=='folded' and self._foldable(s,m):
                    # Whole dealer turn as ONE transition. The predictor's exact recursion already
                    # runs the dealer's rules until control leaves it (player's turn, load
                    # boundary, or player dead), so the turn costs the tree a single node instead
                    # of one level per dealer action. See DEALER_TURN_MODELS.
                    self.folded_turns+=1
                    if self.dealer_skip_model=='front' or (self.dealer_skip_model=='gated'
                            and self.predictor.knowledge_gate(s,m)):
                        # 'gated' pays the exact scan only where it can differ; its cap is the
                        # two-hypothesis one that 5.5 measured as already exact.
                        cap=self.front_prefix_cap
                        if cap is None and self.dealer_skip_model=='gated': cap=GATED_FRONT_CAP
                        endpoints = self.predictor.control_endpoints_front(
                            s,m,remaining=self.fold_actions,cap=cap)
                    else:
                        endpoints = self.predictor.control_endpoints(s,m,remaining=self.fold_actions)
                    for endpoint in endpoints:
                        if endpoint.probability<=1e-15: continue
                        raw.append((endpoint.probability,endpoint.state,endpoint.memory,
                            'dealer_turn:dmg=%d:actions=%d'%(endpoint.damage_to_player,endpoint.actions)))
                else:
                    prepared=self.predictor._prepare_memory(s,m)
                    for pa,item,source in self.predictor._action_cases(s,prepared):
                        self.check()
                        if item=='SHOOT':
                            rs=self.predictor._shoot(s,prepared,str(source))
                            raw.extend((pa*p,ns,nm,label) for p,ns,nm,label,_ in rs)
                        else:
                            rs=self.predictor._use_item(s,prepared,item,str(source))
                            # Dealer's phone/magnifier outcome is PRIVATE; only item use is observed.
                            raw.extend((pa*p,ns,nm, 'dealer:'+item+':'+str(source)+(label if item=='BEER' else '')) for p,ns,nm,label in rs)
            for p,ns,nm,obs in raw:
                self.world_transitions+=1
                if ns.dealer_hp <= 0: ns=ns.replace(stage_won=True,player_turn=False)
                key=(visible(ns),obs)
                if self.mode=='internal': key+=(ns.beliefs,nm)
                buckets[key].append((w*p,ns,nm))
        result=tuple((sum(p for p,_,_ in rows),self._intern(self.search_group(canonical(rows)))) for rows in buckets.values())
        self.transitions[cache_key]=result
        self.branch_observations[cache_key]=tuple(str(key[1]) for key in buckets)
        return result

    def _report(self, group, action, depth, triple):
        """Publish one searched (group, action) for the plan cache and the diagnostics.

        This is a write-only side channel: nothing inside the recursion reads it back, so a
        bounded LRU here can only cost a reused plan step, never a wrong number.
        """
        key=(group,action_key(action) if action else None,depth)
        self.q_values[key]=triple[0]
        self.q_costs[key]=triple[1]
        self.q_outcomes[key]=triple[2]

    def action_promise(self, group, action, depth):
        """Cheap order estimate for one candidate: what the PREVIOUS layer thought of it.

        Only used to sequence the candidates inside a max node, never to value one; see
        bounded_choices. A miss keeps the input order, which is what the search did before.
        """
        known = self.q_values.get((group, action_key(action), depth-1))
        if known is None:
            self.star_order_misses += 1
            return None
        self.star_order_hits += 1
        return known

    def bounded_choices(self, group, acts, depth):
        """``[(triple, action, index)]`` for the max node at ``group``, with star pruning.

        Two things happen here that do not happen in the plain list comprehension this used to
        be, and both are needed for the chance-node bound in q() to fire at all:

          * candidates are visited in the order the PREVIOUS iterative-deepening layer ranked
            them, so the bound is a strong one early instead of whatever `legal_player_actions`
            happened to put first;
          * each candidate after the first is given the running best as a bound, so its chance
            node can stop summing as soon as it cannot catch up.

        choice_key uses rounded value, rounded cost and finally the position
        in the original list. Reordering cannot break ties by visit order.
        """
        if len(acts) < 2 or (self.star_pruning == 'off' and not self.star_order):
            return [(self.q(group, a, depth), a, i) for i, a in enumerate(acts)]
        bounded = self.star_pruning != 'off'
        order = (sorted(range(len(acts)),
            key=lambda i: (-(self.action_promise(group, acts[i], depth) or 0.0), i))
            if self.star_order else list(range(len(acts))))
        rows = []
        best = None
        for i in order:
            a = acts[i]
            triple = self.q(group, a, depth, bound=best if bounded else None)
            rows.append((triple, a, i))
            if best is None or triple[0] > best:
                best = triple[0]
        return rows

    @staticmethod
    def choice_key(row):
        """The max-node comparator; ``index`` last keeps ties in the original action order."""
        return (round(row[0][0], 8), -round(row[0][1], COST_DIGITS), -row[2])

    def value(self, group, depth):
        """Return ``(value, plan_cost, outcome_distribution)`` for one information set.

        The triple is returned rather than stashed in shared maps.  Those maps used to be the
        channel through which q() read a child's cost and outcome back, which made them
        load-bearing algorithm state: evicting an entry silently replaced a real cost with 0
        and a real outcome with "fully unresolved", and the corruption propagated upward into
        the advice.  Returning the values keeps every remaining map a true cache.
        """
        self.check()
        first=next(iter(group))[1]
        if first.player_dead or first.stage_won or first.load_boundary or first.shells==0:
            # Terminal and boundary groups were the ONLY ones never memoised: this branch used to
            # return before the exact/memo probes below, so the same finished group was re-priced
            # on every visit from every parent. Its value is a pure function of the group, so it
            # belongs in a cache like everything else.
            cached=self.leaf_values.get(group)
            if cached is not None:
                self.hits+=1
                return cached
            if self.continuation is not None:
                triple=(self.continuation.score(group,self.stage_index,self.bank_on_win),
                        0.0,self.outcome(first))
            else:
                triple=(sum(p*self.heuristic(s) for p,s,_ in group),0.0,
                    tuple(sum(p*self.outcome(s)[i] for p,s,_ in group) for i in range(4)))
            self.leaf_values[group]=triple
            return triple
        if group in self.exact:
            self.hits+=1
            value,cost,outcome,action=self.exact[group]
            if action is not None:
                self.policy[(group,depth)]=action
                self._report(group,action,depth,(value,cost,outcome))
            return (value,cost,outcome)
        if depth<=0:
            self.cutoffs+=1
            if self.continuation is not None:
                return (self.continuation.score(group,self.stage_index,self.bank_on_win),
                        0.0,(0.,0.,0.,1.))
            return (sum(p*self.heuristic(s) for p,s,_ in group),0.0,(0.,0.,0.,1.))
        key=(group,depth) # Remaining depth is part of the cache identity.
        if key in self.memo:
            self.hits+=1
            value,cost,outcome,complete,action=self.memo[key]
            if not complete:self.cutoffs+=1
            if action is not None:
                self.policy[key]=action
                self._report(group,action,depth,(value,cost,outcome))
            return (value,cost,outcome)
        self.nodes+=1
        before=self.cutoffs
        best=None
        if first.player_turn:
            acts=self.offered_actions(group)
            # The in-tree policy stays value-greedy: the probability report is documented as
            # "chosen heuristic continuation", so changing the continuation rule here would
            # silently change what those numbers mean.  The risk-aware band is applied where
            # a decision is actually surfaced, in solve().
            choices=self.bounded_choices(group,acts,depth)
            if choices:
                triple,best,_index=max(choices,key=self.choice_key)
                self.policy[key]=best
                self._report(group,best,depth,triple)
            else:
                triple=(self.heuristic(first),0.0,(0.,0.,0.,1.))
        else:
            triple=self.q(group,None,depth)
            self._report(group,None,depth,triple)
        # BudgetExceeded unwinds before this write: no truncated result pollution.
        complete=self.cutoffs==before
        self.memo[key]=(triple[0],triple[1],triple[2],complete,best)
        # A subtree that reached terminals without any cutoff has a depth-independent value,
        # which is why the exact table is keyed by the information set alone.
        if complete:
            self.exact[group]=(triple[0],triple[1],triple[2],best)
        return triple

    def q(self, group, action, depth, bound=None):
        """Return ``(expected value, expected plan cost, outcome distribution)``.

        ``bound`` (see STAR_PRUNING_MODELS) is the value of an alternative the CALLER already
        has. When the partial sum of this chance node can no longer reach it, the remaining
        children are not expanded. In 'dry' mode the test is evaluated and counted but the sum
        continues, so the returned triple is bit-for-bit the unpruned one.
        """
        value=0.0
        cost=self.action_cost(action)
        outcome=[0.,0.,0.,0.]
        folded=action is None and self.dealer_turn_model=='folded'
        # Star1 pruning, only when the caller already has an alternative to beat. With the
        # default model `star` is False and the loop below is exactly the loop the solver
        # always had -- one local bool test per child, measured at well under 1% (see the
        # note on STAR_PRUNING_MODELS).
        star=bound is not None and self.star_pruning!='off'
        dry=star and self.star_pruning=='dry'
        limit=bound-STAR_MARGIN if star else 0.0
        mass=0.0
        for p,child in self.branch(group,action):
            if star:
                if p<=0.0 and not dry:
                    # A zero-probability outcome cannot move the value, the cost or the outcome
                    # distribution, and the child would be searched for nothing. 'dry' keeps the
                    # baseline traversal so its numbers stay bit-identical.
                    self.star_zero_children+=1
                    continue
                if value + (1.0-mass)*VALUE_CEILING <= limit:
                    self.star_prunes+=1
                    self.star_pruned_mass += 1.0-mass
                    if not dry:
                        # The mass we refused to expand is ignorance, not a resolved outcome.
                        outcome[3] += 1.0-mass
                        return (value, cost, tuple(outcome))
            if folded:
                # A folded turn is ONE transition, so it does not charge the tree a level per
                # dealer action -- that is the whole point. The exception is an endpoint that is
                # still the dealer's turn, which happens when the fold hit its action budget
                # (`fold_actions`); that one really is a continuation and pays a level, so the
                # recursion cannot spin on it.
                first=next(iter(child))[1]
                still_dealer = not (first.player_turn or first.player_dead or first.load_boundary
                    or first.stage_won or first.shells==0)
                child_depth = depth-1 if still_dealer else depth
            else:
                child_depth = depth-1
            mass+=p
            child_value,child_cost,child_outcome=self.value(child,child_depth)
            value+=p*child_value
            cost+=p*child_cost
            for i in range(4):outcome[i]+=p*child_outcome[i]
        return (value,cost,tuple(outcome))

    @staticmethod
    def action_cost(action):
        if not action:return 0.0
        return .01+(1+bool(action.get('steal')) if action.get('type')=='USE_ITEM' else 0)

    @staticmethod
    def band_width(top):
        return TIE_BAND_ABSOLUTE + TIE_BAND_RELATIVE * abs(top)

    def ordered_rows(self, rows):
        """Rank (action, score, cost, outcome) rows, best first.

        Candidates inside the indifference band are compared by the outcome distribution
        (resolved death, then whether survival was proven, then win, then how well explored,
        then the expectimax value, then plan cost -- see risk_key); everything outside the band
        keeps the original value-first ordering, so the band can only ever reorder near-ties.
        """
        rows=list(rows)
        if not rows:return []
        top=max(row[1] for row in rows)
        width=self.band_width(top)
        close=sorted((row for row in rows if top-row[1]<=width),
            key=lambda row:risk_key(row,self.survival_flag(row[0])),reverse=True)
        far=sorted((row for row in rows if top-row[1]>width),
            key=lambda row:(-round(row[1],8),round(row[2],COST_DIGITS)))
        return close+far

    @staticmethod
    def certain_win(outcome):
        """True when this outcome is a resolved, certain victory.

        A certain win maximizes the current win probability. Retained inventory
        can still differentiate winning strategies when the table carries over.
        """
        return outcome[0] >= 1.0 - 1e-9 and outcome[3] <= 1e-9

    def stalled(self, scores, started):
        """Whether "nothing better for stall_seconds" has run out; see STALL_EPS.

        Called once per completed layer. An improvement resets the clock; otherwise the search
        stops when the clock has run past the interval. Reported as its own stop reason so a
        replay can tell "we ran out of budget" from "we decided we were done".
        """
        top=max(scores.values()) if scores else None
        now=time.perf_counter()
        if top is not None and (self.stall_best is None or top>self.stall_best+STALL_EPS):
            self.stall_best=top
            self.stall_since=now
            return False
        if self.stall_since<=0.0:
            self.stall_since=started
        if now-self.stall_since>=self.stall_seconds:
            self.stall_hits+=1
            return True
        return False

    def root_settled(self, group, actions):
        """True when no deeper layer could change any root action's value.

        A child already in the exact table has a value that does NOT depend on the remaining
        depth (it was computed with no cutoff anywhere below it -- see value()), and a terminal
        or boundary child is priced by a static formula. So if every child of every candidate is
        one of those, the root ranking is a FIXED POINT of iterative deepening: every deeper
        layer would recompute the same numbers.

        That makes this an exit rather than an approximation -- the recommendation, the score,
        plan_cost and the outcome distribution are the values the deeper layers would have
        produced anyway. It is the case the `cutoffs == before` test cannot see: cutoffs that
        happen only in the subtrees of candidates the max node does not choose, and under the
        folded dealer model, still leave every root action's value already exact.

        Measured on the layer-movement corpus (tests/_probe_layer_movement.py): every layer this
        skips is a layer in which no candidate's value moved at all.

        It is therefore sound -- and VACUOUS. tests/verify_root_settled_equivalence.py runs it
        against the same corpus at 40000 nodes: the exit fires 0/12 times, the answers and the
        plans are identical 12/12, and the depth reached is the same 12/12, because the cases in
        which the condition holds are exactly the cases `cutoffs == before` already catches. The
        layers that DO keep the loop running contain cutoffs in subtrees under candidates the
        max node does not choose, whose values are exact but whose `complete` flag is not, so
        this test can never see them. Left disabled by default.
        """
        exact=self.exact
        for action in actions:
            for _p,child in self.branch(group,action):
                if child in exact: continue
                first=next(iter(child))[1]
                if (first.player_dead or first.stage_won or first.load_boundary
                        or first.shells==0): continue
                return False
        return True

    def root_trial(self, group, actions, depth, previous):
        """One iterative-deepening layer: q() for every root action, best-scoring action first.

        The root is the one place where a pruned action saves its WHOLE subtree -- the actions
        lead to different states, so nothing another action does can pre-populate the caches of
        the skipped one. That is why the bound is offered here (see STAR_PRUNING_MODELS) even
        though the same test inside a max node turned out to save almost nothing: deeper down,
        the tree is a DAG whose information sets are reached from many parents, so a skipped
        child was usually already in the memo.

        Ordering uses the PREVIOUS layer's scores, which is a far better signal than the
        per-(group, action, depth) probe bounded_choices has to work with, and every layer after
        the first already knows the previous one.

        Returns ``(trial, pruned_keys)``. A pruned action's triple is a LOWER bound on its own
        value, always below the running best by more than STAR_MARGIN, so it can never be the
        action the layer recommends; it is reported separately rather than silently published
        as if it had been searched.
        """
        star=self.star_pruning!='off'
        if len(actions)<2 or (not star and not self.star_order):
            return {action_key(a):self.q(group,a,depth) for a in actions}, ()
        # Ordering and the bound are INDEPENDENT switches: 'dry' has to count the bound without
        # reordering anything, or it stops being the bit-identical comparator the headroom
        # measurement rests on. (It did stop being one until this line was removed: the
        # unconditional sort below reordered the root layer in every non-'off' model, which
        # changed which subtrees were cached first and so changed node counts under a budget.)
        order=(sorted(actions,key=lambda a:-previous.get(action_key(a),0.0))
               if self.star_order else list(actions))
        trial={}
        pruned=[]
        best=None
        for a in order:
            count=self.star_prunes
            triple=self.q(group,a,depth,bound=best if star else None)
            trial[action_key(a)]=triple
            if best is None or triple[0]>best:
                best=triple[0]
            if self.star_prunes!=count and self.star_pruning=='on':
                pruned.append(action_key(a))
        return trial, tuple(pruned)

    def _finish_chamber(self, group, actions, depth):
        """Publish one complete pass or keep the previous layer, including its preview.

        A separate context owns the exact table. The two passes share the request's
        original clock and node budget. Neither a partial value nor a partial plan
        may escape a cancelled or resource-limited pass.
        """
        import native_backend
        remaining = self.max_nodes - self.nodes
        if remaining <= 0:
            self.stop_reason = 'node_limit'
            raise BudgetExceeded
        before = (self.nodes, self.hits, self.cutoffs, self.world_transitions,
                  self.branch_cache_hits, self.folded_turns)
        workers = native_backend.worker_count(depth, actions)
        start = time.perf_counter()
        trial = native_backend.NativeSearch(self, group, actions, remaining=remaining)
        committed = False
        try:
            values = trial.layer(self, actions, depth, exact=True, workers=workers)
            self.native.close()
            self.native = trial
            committed = True
            return values
        finally:
            if not committed:
                trial.close()
            self.exact_stats = dict(complete=committed, horizon=depth, workers=workers,
                posterior_weights='integer' if trial.integer_weights else 'decimal',
                nodes=self.nodes, unique=trial.stats.exact, warmup_nodes=before[0],
                elapsed_ms=round((time.perf_counter()-start)*1000,2))
            self.nodes += before[0]
            self.hits += before[1]
            self.cutoffs += before[2]
            self.world_transitions += before[3]
            self.branch_cache_hits += before[4]
            self.folded_turns += before[5]

    def search_layers(self, group, actions, max_depth, started, *, prove=False):
        """The iterative-deepening root loop, shared by solve() and the plan-reuse check.

        Returns ``(scores, costs, outcomes, completed, iterations, exhausted)``.

        A short plan check uses scores and fully resolved outcome masses.
        It can skip proof work, belief reports, previews and root branch
        descriptions. No cutoff estimate is treated as a resolved outcome.
        """
        if self.engine != 'python':
            import native_backend
            self.native = native_backend.create(self, group, actions, max_depth)
        horizon = None
        self.tree_complete = False
        self.exact_stats = {}
        if (self.native is not None and self.native.supports_exact and not self.stall_seconds
                and self.native.horizon <= max_depth and self.native.horizon > 1):
            # Short and node-constrained requests need incremental results.
            # A full pass becomes useful once it can reasonably fit the cap.
            enabled = self.exact_chamber
            if enabled is None:
                enabled = self.engine == 'auto' and (self.max_nodes >= FULL_PASS_AUTO_NODES or
                    (self.max_nodes >= 500000 and self.native.horizon <= 16))
            if enabled:
                horizon = self.native.horizon
        if prove:
            # A completed full pass already measures the risk of every
            # candidate. The separate reachability test can itself exhaust
            # the request on a large inventory. Defer it in that mode.
            self.proven_safe = horizon is None and self._bounded_reachability(
                group, min(.25, self.seconds*.15))
            self.survival = {}
            self.survival_stats = {}
        # A depth-zero fallback is only needed when the first layer fails, or
        # for ordering in Python. Avoid repeating every player transition five
        # times and constructing Python leaves for a completed native search.
        def fallback():
            scores, outcomes = {}, {}
            for action in actions:
                score, mass = 0.0, [0.0]*4
                for w, s, _ in group:
                    for ts in apply_player_action(s, action):
                        weight = w*ts.probability
                        score += weight*self.heuristic(ts.state)
                        for i, x in enumerate(self.outcome(ts.state)):
                            mass[i] += weight*x
                scores[action_key(action)] = score
                outcomes[action_key(action)] = tuple(mass)
            return scores, outcomes
        scores,outcomes = fallback() if self.native is None else ({}, {})
        iterations=[]
        costs={action_key(a):self.action_cost(a) for a in actions}
        completed=0
        exhausted=False
        # Publish a quick incumbent before a long full pass. No layer is
        # presented as searched unless every candidate in it was evaluated.
        schedule = range(1,max_depth+1)
        if horizon is not None:
            warmup = min(horizon-1, 4 if horizon >= 16 else 1)
            schedule = (*range(1,warmup+1),horizon)
        for depth in schedule:
            layer_started=time.perf_counter()
            try:
                before=self.cutoffs
                if depth == horizon:
                    trial,pruned = self._finish_chamber(group, actions, depth)
                elif self.native is not None:
                    trial,pruned = self.native.layer(self, actions, depth)
                else:
                    trial,pruned = self.root_trial(group, actions, depth, scores)
            except BudgetExceeded:
                exhausted=True
                break
            scores={k:v[0] for k,v in trial.items()}
            costs={k:v[1] for k,v in trial.items()}
            outcomes={k:v[2] for k,v in trial.items()}
            completed=depth
            layer_seconds=time.perf_counter()-layer_started
            self.star_root_pruned=set(pruned)
            top=self.ordered_rows([(a,scores[action_key(a)],costs[action_key(a)],outcomes[action_key(a)]) for a in actions])[0]
            iteration={'depth':depth,'elapsed_ms':round((time.perf_counter()-started)*1000,2),'nodes':self.nodes,
                'incumbent_action':top[0],
                'ranking':[{'action':a,'score':scores[action_key(a)],'plan_cost':costs[action_key(a)],'probabilities':self.probability_report(outcomes[action_key(a)],a)} for a in actions]}
            if pruned:iteration['not_searched']=[str(k) for k in pruned]
            iterations.append(iteration)
            self.on_iteration(iteration)
            if self.cutoffs==before:
                self.tree_complete = not pruned and all(v[3] < 1e-9 for v in outcomes.values())
                break
            if horizon is not None:
                continue
            if self.stall_seconds and self.stalled(scores,started):
                self.stop_reason='stalled'
                break
            if self.stop_when_root_settled and self.root_settled(group, actions):
                # Every candidate's value is already depth-independent, so the layers the old
                # loop would run next can only reproduce this ranking. See root_settled.
                self.settled_depth=completed
                self.stop_reason='root_settled'
                break
            # The pass above still had cutoffs somewhere, so the old loop would keep deepening.
            # More depth cannot improve a certain win probability. Residue and
            # plan cost may still differ, especially across the carry boundary.
            #
            # Measured on a recorded position that ran the full 500s budget: the certain win
            # appeared at depth 4 after 18.1 s, and depths 5 and 6 changed nothing but the
            # item-cost comparison. See tests/verify_proven_win_exit.py.
            #
            # It is right about the WIN and wrong about what the win leaves behind. So the exit
            # is deferred by one layer -- but only when a commuting item's use would actually
            # improve the residue, and only when the layer just finished was cheap enough that
            # one more is affordable. See COMMUTING_ITEMS.
            if self.stop_when_proven_win:
                if self.certain_win(top[3]):
                    if (not self.proven_win_deferred
                            and self.certain_win_free_premove(top[0], group)
                            and self._extra_layer_is_affordable(layer_seconds)):
                        # One extra layer, so the composite "free item, then the same winning
                        # shot" line gets evaluated at all. The next certain win stops for real.
                        self.proven_win_deferred=True
                    else:
                        self.stop_reason='proven_win'
                        break
        if not scores:
            scores,outcomes = fallback()
        if prove and any(p[3] > 1e-9 for p in outcomes.values()):
            self._resolve_uncertainty(group, actions, bounded=horizon is not None)
        return scores,costs,outcomes,completed,iterations,exhausted

    def _resolve_uncertainty(self, group, actions, *, bounded):
        """Refine risk bounds only for a truncated recommendation.

        In full-pass mode both diagnostics must fit the original time
        allowance. Failure to prove anything leaves the unresolved mass
        visible. Preserve the original proof schedule in incremental mode.
        """
        remaining = None
        if bounded:
            if self.stop_reason in ('cancelled', 'memory_limit', 'time_limit') or self.cancelled():
                return
            deadline = self.deadline
            now = time.perf_counter()
            if now >= deadline:
                return
            self.proven_safe = self._bounded_reachability(group, min(.08, (deadline-now)*.2))
            remaining = deadline-time.perf_counter()
            if remaining <= 0 or self.cancelled():
                return
        if not self.proven_safe:
            if self.native is not None:
                self.survival = self.native.proof(self, actions, remaining=remaining)
            else:
                self.survival = self.survival_report(group, actions)

    def prepare_root(self, group, max_depth, t):
        """The setup solve() and score_actions() share: normalise, prove nothing, list actions."""
        input_worlds=len(group)
        group=self._intern(self.search_group(group))
        # Fold the belief support out of the world product when the worlds are one state
        # repeated (see collapse_group).  `input_worlds` stays the model's hypothesis count for
        # every diagnostic, so nothing downstream silently starts reporting 1.
        merged=collapse_group(group) if self.collapse_worlds else None
        if merged is not None:
            group=self._intern(merged)
        self.deadline=t+self.seconds
        # The inner lookahead searches are given the same depth allowance as this one.
        self.depth_allowance=max_depth
        actions=self.actions(group)
        if not actions: return group,actions,None,input_worlds,merged
        # Drop actions that provably spend an item for nothing (see inert_actions). They are
        # weakly dominated, and because their value legitimately ties the position's own value
        # they would otherwise win the odd tie and get recommended -- which is exactly the
        # "used the magnifier twice" report. At least one action is always kept.
        inert=self.inert_actions(group,actions)
        actions=self.offered_actions(group,actions)
        return group,actions,inert,input_worlds,merged

    def score_actions(self, group, max_depth=20, *, with_choice=False):
        """Run the reuse check without proofs, previews or result assembly.

        When requested, also report the normal root choice if every outcome
        is resolved. Partial scores cannot settle a near tie on risk alone.
        """
        t=time.perf_counter()
        group,actions,_inert,_worlds,_merged=self.prepare_root(group,max_depth,t)
        if not actions: return ({},None) if with_choice else {}
        try:
            scores,costs,outcomes,completed,_,_=self.search_layers(group,actions,max_depth,t)
            if not with_choice:
                return scores
            choice=None
            if completed and self.tree_complete and all(p[3]==0. for p in outcomes.values()):
                rows=[(a,scores[action_key(a)],costs[action_key(a)],outcomes[action_key(a)])
                      for a in actions]
                choice=action_key(self.ordered_rows(rows)[0][0])
            return scores,choice
        finally:
            self.close_native()

    def close_native(self):
        if self.native is not None:
            self.native.close()
            self.native = None

    def solve(self, group, max_depth=20):
        try:
            return self._solve(group, max_depth)
        finally:
            self.close_native()

    def _solve(self, group, max_depth):
        t=time.perf_counter()
        group,actions,inert,input_worlds,merged=self.prepare_root(group,max_depth,t)
        if not actions: return {'error':'No legal player action'}
        searched_worlds=sum(len(s.beliefs) for _p,s,_m in group)
        scores,costs,outcomes,completed,iterations,exhausted=self.search_layers(
            group,actions,max_depth,t,prove=True)
        rows=[(a,scores[action_key(a)],costs[action_key(a)],outcomes[action_key(a)]) for a in actions]
        ranked=self.ordered_rows(rows)
        best=ranked[0][0]
        if self.native is not None:
            self.native.publish(self, group, actions, best, completed)
        steps,stop=self.preview(group,best,completed)
        resources=self.resource_reports(group,ranked,max_depth)
        return {'action':best,'score':round(scores[action_key(best)],5),'mode':self.mode,
            'value_model':'continuation' if self.continuation is not None and completed else 'linear',
            'steps':steps,'plan_stop':stop,
            # What the model believed before it searched; recorded with the suggestion so a
            # finished game can be audited (see belief_report).
            'belief':self.belief_report(group),
            'probabilities':self.probability_report(outcomes[action_key(best)],best),
            **self.goal_report(scores[action_key(best)],outcomes[action_key(best)]),
            # How much of the reported score came from real evaluation rather than the
            # depth/leaf heuristic. Low values mean the suggestion rests on the cutoff.
            'confidence':round(1.0-outcomes[action_key(best)][3],4),
            'debug':{'stop_reason':self.stop_reason or ('chamber_solved' if all(v[3]<1e-9 for v in outcomes.values()) else 'depth_limit'),
                'engine':'native' if self.native is not None else 'python',
                'engine_note':self.engine_note,'native_stats':self.native_stats,
                'tree_complete':self.tree_complete,'exact_chamber':dict(self.exact_stats),
                'deep_cache':self.engine=='deep',
                'stage':self.stage_index,'clear_after_win':self.clear_after_win if self.stage_index else None,
                'bank_on_win':self.bank_on_win,
                'input_worlds':input_worlds,'search_worlds':searched_worlds,
                # How the belief support was carried. `worlds_in` is the model's hypothesis
                # count (beliefs x order hypotheses x phone masks); `worlds_searched` is the
                # number of states the tree pushed through the rules, which is 1 when the
                # support was folded into a single state; `belief_support` is the number of
                # shell sequences.  worlds_in == belief_support for every expanded group.
                'world_collapse':{'enabled':bool(self.collapse_worlds),'applied':merged is not None,
                    'worlds_in':input_worlds,'worlds_searched':len(group),
                    'belief_support':searched_worlds},
                'world_transitions':self.world_transitions,'branch_cache_hits':self.branch_cache_hits,'cutoff_visits':self.cutoffs,
                'cache_sizes':{'values':len(self.memo),'transitions':len(self.transitions),'exact':len(self.exact)},
                'cache_limits':{'values':self.memo_limit,'transitions':self.transition_limit,'exact':self.memo_limit},
                'boundary_lookahead':{'model':self.boundary_lookahead,'hits':self.boundary_hits,
                    'misses':self.boundary_misses,'starved':self.boundary_starved,
                    'inner_nodes':self.boundary_spent,'distinct_keys':len(self.boundary_keys),
                    'per_key_nodes':self.boundary_nodes,'total_node_cap':self.boundary_total_nodes},
                'effective_budget':{'seconds':self.seconds,'nodes':self.max_nodes,'depth':max_depth,
                    # 0 means the fixed clock/node cap is the only stopping rule; a positive
                    # value is the "no better strategy for X seconds" budget (see STALL_EPS).
                    'stall_seconds':self.stall_seconds},'iterations':iterations,
                # Whether the player was PROVEN to be able to survive this chamber, and what it
                # cost. `proven` of `actions` root actions keep a survival-forcing strategy.
                'survival_proof':dict(self.survival_stats,proven_safe=self.proven_safe),
                # Actions dropped for spending an item without changing anything, so a replay
                # shows the model declined them on purpose rather than never seeing them.
                'inert_actions_dropped':[str(k) for k in sorted(inert)]},
            'plan_cost':round(costs[action_key(best)],5),
            'tie_break':'Within %.3g points, prefer lower observed death mass, proven survival, wins, less unknown mass, expectimax value and lower cost'%self.band_width(max(row[1] for row in rows)),
            'depth':completed,'nodes':self.nodes,'cache_hits':self.hits,'budget_hit':exhausted,
            'elapsed_ms':round((time.perf_counter()-t)*1000,2),'worlds':searched_worlds,
            'ranking':[{'action':a,'score':round(v,5),'plan_cost':cost,
                'probabilities':self.probability_report(outcome,a),'branches':self.root_branches(group,a),
                **resources.get(action_key(a),{})} for a,v,cost,outcome in ranked],
            'objective':('estimated chance of reaching the next inventory clear or cash-out'
                         if self.continuation is not None and completed else
                         'bounded chamber survival/advantage; scores are NOT win probabilities'),
            'limitations':['dealer model adapted from emlp; full live rule parity is not yet proven',
            'public inventory order is approximated according to the selected order model']}

    def goal_report(self,score,outcome):
        """Report only the selected policy, after ranking, for the validated horizon."""
        if (self.mode!='public' or self.continuation is None or self.stage_index not in (1,2,3)
                or not self.tree_complete or outcome[3]!=0.):
            return {}
        from continuation import goal_probability
        carry=self.stage_index==3 and not self.bank_on_win
        try:
            raw=goal_probability(score,outcome[1],False)
            estimate=goal_probability(score,outcome[1],carry)
        except ValueError:
            # A numerical inconsistency cannot turn into a displayed probability.
            return {}
        return {'goal_estimate':dict(kind='bank' if self.bank_on_win else 'carry' if carry else 'stage',
                                     probability=estimate,raw=raw,adjusted=estimate!=raw)}

    def resource_reports(self,group,rows,max_depth):
        """Account for short trees solved during warm-up, too.

        The incremental search has no ledgers. When it already resolved
        every outcome, trace the same (small) tree in a separate context
        within the original budget. Never replace a score, preview or
        recommendation to obtain an optional diagnostic.
        """
        if self.native is None or not self.tree_complete:
            return {}
        def reports(ctx):
            return {action_key(a):self.resource_report(a,o,ctx) for a,_,_,o in rows}
        if self.exact_stats.get('complete'):
            return reports(self.native)
        if (self.exact_chamber is False or not self.native.supports_exact or
                self.native.horizon>max_depth or self.stall_seconds or
                self.cancelled() or self.deadline<=time.perf_counter() or
                self.nodes>=self.max_nodes):
            return {}
        import native_backend
        from copy import copy
        actions=[a for a,_,_,_ in rows]
        aux=copy(self)
        ctx=native_backend.NativeSearch(aux,group,actions,remaining=self.max_nodes-self.nodes)
        try:
            trial,_=ctx.layer(aux,actions,ctx.horizon,exact=True)
            for a,v,c,o in rows:
                value,cost,prob=trial[action_key(a)]
                if any(not math.isclose(x,y,rel_tol=0,abs_tol=1e-8)
                       for x,y in zip((v,c,*o),(value,cost,*prob))):
                    return {}
            return reports(ctx)
        except BudgetExceeded:
            return {}
        finally:
            ctx.close()

    def resource_report(self,action,outcome,ctx=None):
        """Trace the chosen continuation, conditional on its public endpoint.

        Spent counts measure withdrawal from each actor's own bag. Stolen
        items are separate. Never add these quantities to the objective.
        """
        if ctx is None:
            if self.native is None or not self.exact_stats.get('complete'):
                return {}
            ctx=self.native
        values=ctx.ledger(action)
        fields=('player_spent','player_stole','dealer_spent','dealer_stole')
        report={field:round(x,7) for field,x in zip(fields,values[:4])}
        for name,mass,start in (('win',outcome[0],4),('reload',outcome[2],7)):
            if mass<1.e-10:
                continue
            mine,theirs,score=values[start:start+3]
            kept=(True if name=='reload' else
                  None if self.stage_index is None else
                  not (self.clear_after_win or self.bank_on_win))
            child=dict(mass=round(mass,10),mine=round(mine/mass,6),
                       theirs=round(theirs/mass,6),retained=kept)
            if self.continuation is not None:
                child['estimated_success']=round((score/mass+100.)/200.,9)
            report[name]=child
        return {'resources':report}

    def root_branches(self,group,action):
        key=(group,action_key(action))
        branches=self.transitions.get(key)
        # The label table is a separate LRU, so it can evict a key the branch table still
        # holds; report no branches rather than raising on a diagnostic-only field.
        labels=self.branch_observations.get(key)
        if branches is None or labels is None:return None
        return [{'probability':p,'observation':labels[i],'public_after':{
            'hp':next(iter(child))[1].hp,'dealer_hp':next(iter(child))[1].dealer_hp,
            'shells':next(iter(child))[1].shells,'player_turn':next(iter(child))[1].player_turn}}
            for i,(p,child) in enumerate(branches)]

    def preview(self, group, action, depth):
        """Only follow already searched, single-observation player continuations."""
        steps=[]
        self.preview_entries=[]
        for _ in range(8):
            self.preview_entries.append((group,action,depth))
            steps.append(action)
            branches=self.transitions.get((group,action_key(action)))
            if not branches:return steps,'budget'
            if len(branches)!=1:return steps,'observation'
            group=branches[0][1]
            first=next(iter(group))[1]
            if first.stage_won or first.player_dead:return steps,'combat_end'
            if first.load_boundary or not first.shells:return steps,'reload'
            if not first.player_turn:return steps,'dealer_turn'
            depth-=1
            action=self.policy.get((group,depth))
            if action is None:return steps,'budget'
        return steps,'limit'

def from_request(req):
    mode=req.get('mode','public')
    if mode not in ('public','internal'): raise ValueError('Invalid mode')
    public=req.get('public',{})
    if mode=='public':
        # Strict allowlist. req.hidden is never read in public mode.
        sequences=public.get('beliefs',[])
    else:
        sequences=[req.get('hidden',{}).get('shells',[])]
    if not sequences or len(sequences)>256: raise ValueError('Missing or excessive shell support')
    seqs=sorted(set(tuple(int(x) for x in seq) for seq in sequences))
    n=len(seqs[0])
    if not 1<=n<=8 or any(len(s)!=n or any(x not in (0,1) for x in s) for s in seqs):
        raise ValueError('Invalid chamber')
    hp=int(public['hp']); dhp=int(public['dealer_hp']); maximum=int(public['max_hp'])
    if not 1<=maximum<=8 or not 1<=hp<=maximum or not 1<=dhp<=maximum: raise ValueError('Invalid health')
    mine=[item_name(x) for x in public.get('items',[])]
    theirs=[item_name(x) for x in public.get('dealer_items',[])]
    if max(len(mine),len(theirs))>8: raise ValueError('Too many items')
    if any(x not in ITEM_NAMES.values() for x in mine+theirs): raise ValueError('Unsupported item')
    stage=public.get('stage')
    if stage is not None and (isinstance(stage,bool) or stage not in (1,2,3)):
        raise ValueError('Invalid stage')
    stage=int(stage) if stage is not None else None
    s=ComboState(hp,maximum,dhp,maximum,bag_from_dict(Counter(mine)),bag_from_dict(Counter(theirs)),
       bool(public.get('self_cuffed')),bool(public.get('dealer_cuffed')),bool(public.get('sawed')),False,
       tuple(seqs),stage or 1,1 if public.get('endless',True) else 0)
    s=s.replace(dealer_recovering=bool(public.get('dealer_recovering')),self_recovering=bool(public.get('self_recovering')))
    if mode=='internal':
        h=req['hidden']
        mem=DealerMemory(ordered=True,dealer_order=tuple(item_name(x) for x in h.get('dealer_order',theirs)),
                         player_order=tuple(item_name(x) for x in h.get('player_order',mine)),
                         known_positions=tuple((int(k),int(v)) for k,v in h.get('dealer_known',[])))
        memories=[(1.0,mem)]
    else:
        memories=dealer_order_hypotheses(s,dealer_order_model(req))
    # Expand hidden physical chambers but keep all worlds inside one information set.
    knowledge=[(0,1.0)]
    if mode=='public':
        knowledge=public.get('dealer_phone_prior',knowledge)
        if not knowledge or len(knowledge)>256: raise ValueError('Invalid phone prior')
        knowledge=[(int(mask),float(p)) for mask,p in knowledge]
        if any(mask<0 or mask>=(1<<n) or not math.isfinite(p) or p<=0 for mask,p in knowledge):
            raise ValueError('Invalid phone prior')
    group=canonical((p*kp/len(seqs),s.replace(beliefs=(seq,)),
        mem.replace(known_positions=tuple((i,seq[i]) for i in range(n) if mask & (1<<i))) if mode=='public' else mem)
        for seq in seqs for p,mem in memories for mask,kp in knowledge)
    solver=Solver(mode,req.get('seconds',1),req.get('max_nodes',30000),bool(req.get('extended_budget',False)))
    solver.engine = req.get('engine', 'python')
    solver.exact_chamber = req.get('exact_chamber')
    if solver.exact_chamber is not None and not isinstance(solver.exact_chamber,bool):
        raise ValueError('Invalid exact_chamber')
    solver.stage_index = stage
    solver.clear_after_win = stage in (1,2)
    if not isinstance(req.get('bank_on_win',False),bool):
        raise ValueError('Invalid bank_on_win')
    solver.bank_on_win = stage==3 and req.get('bank_on_win',False)
    if solver.engine not in ('python', 'native', 'auto', 'deep'):
        raise ValueError('Invalid search engine')
    solver.collapse_worlds=bool(req.get('collapse_worlds',DEFAULT_COLLAPSE_WORLDS))
    weight=float(req.get('reserve_weight',0))
    if not math.isfinite(weight) or not 0<=weight<=6:raise ValueError('Invalid reserve weight')
    solver.reserve_weight=weight if public.get('retain_items',False) else 0.0
    model=req.get('item_value_model',DEFAULT_ITEM_VALUE_MODEL)
    if model not in ITEM_VALUE_MODELS: raise ValueError('Invalid item value model')
    solver.item_value_model=model
    defer=req.get('defer_option_model',DEFAULT_DEFER_OPTION_MODEL)
    if defer not in DEFER_OPTION_MODELS: raise ValueError('Invalid defer option model')
    solver.defer_option_model=defer
    deal=req.get('reload_deal_model',DEFAULT_RELOAD_DEAL_MODEL)
    if deal not in RELOAD_DEAL_MODELS: raise ValueError('Invalid reload deal model')
    solver.reload_deal_model=deal
    turn=req.get('dealer_turn_model',DEFAULT_DEALER_TURN_MODEL)
    if turn not in DEALER_TURN_MODELS: raise ValueError('Invalid dealer turn model')
    solver.dealer_turn_model=turn
    skip=req.get('dealer_skip_model',DEFAULT_DEALER_SKIP_MODEL)
    if skip not in DEALER_SKIP_MODELS: raise ValueError('Invalid dealer skip model')
    solver.dealer_skip_model=skip
    cap=req.get('front_cap')
    if cap is not None:
        cap=int(cap)
        if cap < 1: raise ValueError('Invalid front cap')
    solver.front_prefix_cap=cap
    solver.fold_actions=max(1,int(req.get('fold_actions',FOLD_MAX_ACTIONS)))
    solver.stop_when_proven_win=bool(req.get('optimize_proven_win',True))
    stall=float(req.get('stall_seconds',0) or 0)
    if not math.isfinite(stall) or not 0<=stall<=3600:raise ValueError('Invalid stall seconds')
    solver.stall_seconds=stall
    look=req.get('boundary_lookahead',DEFAULT_BOUNDARY_LOOKAHEAD)
    if look not in BOUNDARY_LOOKAHEAD_MODELS: raise ValueError('Invalid boundary lookahead model')
    solver.boundary_lookahead=look
    solver.boundary_nodes=max(1,int(req.get('boundary_nodes',BOUNDARY_NODES)))
    solver.boundary_seconds=max(0.01,float(req.get('boundary_seconds',BOUNDARY_SECONDS)))
    solver.boundary_total_nodes=max(0,int(req.get('boundary_total_nodes',BOUNDARY_TOTAL_NODES)))
    # Kept so the boundary lookahead can build an inner request with the same order model.
    solver.dealer_order_model=dealer_order_model(req)
    value_model=req.get('value_model','linear')
    if value_model=='continuation':
        solver.use_continuation()
    elif value_model!='linear':
        raise ValueError('Invalid value_model')
    return solver,group

def solve_request(req):
    solver,group=from_request(req)
    return solver.solve(group,int(req.get('max_depth',20)))
