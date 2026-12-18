"""Optional accelerator for the public information-set tree.

No data other than the already filtered public group enters the kernel. A new
context owns all per-search data. Unsupported rules and absent builds fall back
to Python in auto mode. Explicit native mode is strict for measurement.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import math
import os
import time

import native_build
from search_qos import timed_search
from buckshot_don.strong_rule.planning import action_key

ITEMS = ('ADRENALINE', 'BEER', 'BURNER_PHONE', 'CIGARETTE', 'EXPIRED_MEDICINE',
         'HANDCUFFS', 'HANDSAW', 'INVERTER', 'MAGNIFIER')
INDEX = {item: i for i, item in enumerate(ITEMS)}
TARGETS = (None, 'SELF', 'OPPONENT')
REASONS = ('ok', 'node_limit', 'time_limit', 'cancelled', 'memory_limit', 'bad_input', 'error')
I, U, D, P = ct.c_int32, ct.c_uint64, ct.c_double, ct.POINTER
Cancel = ct.CFUNCTYPE(I)
BoundaryFn = ct.CFUNCTYPE(D, I, I, I, I, U, U, U, U)


def fields(names, ctype):
    return [(key, ctype) for key in names.split()]


class Input(ct.Structure):
    _fields_ = ([('weight', D)] + fields('hp dhp flags known_mask live_mask known target cigs', I)
                + fields('mine theirs my_delta dealer_delta', I*9)
                + fields('n count', I) + [('sequences', I*256)])


FEATURES = 70


class Split(ct.Structure):
    _fields_ = [('value',D)] + fields('feature left right',I)


class Fit(ct.Structure):
    _fields_ = [('bias',D),('weights',D*FEATURES),('nodes',P(Split)),('roots',P(I)),
                ('trees',I),('size',I)]


class Forecast(ct.Structure):
    _fields_ = [('boundary',Fit),('open',Fit),('mode',I)] + fields('intercept slope carry stage3',D)


class Config(ct.Structure):
    _fields_ = (fields('reserve unit_p unit_d hp_unit dhp_unit mean', D)
                + fields('prices deal', D*9)
                + fields('max_hp dealer_max_hp stage load repeat_n repeat_draw fold fold_shells '
                         'fold_items option deal_on clear_win filter_inert quota memo_limit max_groups node_limit deep integer_weights', I)
                + [('forecast',P(Forecast))])


class Result(ct.Structure):
    _fields_ = fields('value cost win death reload unknown', D)

    def triple(self):
        return self.value, self.cost, (self.win, self.death, self.reload, self.unknown)


class Line(ct.Structure):
    _fields_ = [('q', Result), ('action', I), ('reserved', I)]


class Stats(ct.Structure):
    _fields_ = fields('nodes hits cutoffs worlds branches folds groups edges exact memo distributions members', U)


@lru_cache(maxsize=1)
def library():
    binary = native_build.target()
    if not native_build.verify(binary):
        raise OSError('missing or stale native build, run python solver/native_build.py')
    lib = ct.CDLL(str(binary))
    ptr = ct.c_void_p
    for name, ret, params in (
        ('abi', I, [P(I)]),
        ('create', I, [P(Config), P(Input), I, Cancel, BoundaryFn, P(ptr)]),
        ('layer', I, [ptr, I, P(I), I, D, P(Result), P(Stats)]),
        ('exact', I, [ptr, P(Input), I, P(I), I, D, P(Result), P(Stats), I]),
        ('features', I, [ptr, P(D)]),
        ('ledger', I, [ptr, I, P(D), I]),
        ('preview', I, [ptr, I, P(Line)]),
        ('proof', I, [ptr, P(I), I, D, I, P(I), P(I)]),
        ('destroy', None, [ptr]),
    ):
        fn = getattr(lib, 'bs_' + name)
        fn.restype, fn.argtypes = ret, params
    sizes = (I*8)()
    expected = list(map(ct.sizeof, (Input, Config, Result, Line, Stats, Split, Fit, Forecast)))
    if lib.bs_abi(sizes) != 4 or list(sizes) != expected:
        raise OSError('incompatible native ABI')
    return lib


def encode(a):
    if a['type'] == 'SHOOT':
        return TARGETS.index(a['target'])
    if a.get('steal'):
        return 12 + INDEX[a['steal']]
    return 3 + INDEX[a['item']]


def decode(n):
    if not 1 <= n <= 20 or n == 12:
        raise ValueError('unknown native action')
    return dict(type='SHOOT' if n < 3 else 'USE_ITEM', target=TARGETS[n] if n < 3 else None,
                item=None if n < 3 else ITEMS[n-3] if n < 12 else ITEMS[0],
                steal=ITEMS[n-12] if n > 12 else None)


def pack(row, p, s, m):
    if m.ordered or m.player_order or m.dealer_order or s.group != 1:
        raise ValueError('requires public uniform endless mode')
    if not 1 <= s.shells <= 8 or not 1 <= len(s.beliefs) <= 256:
        raise ValueError('invalid belief support')
    row.weight = p
    row.hp, row.dhp = s.hp, s.dealer_hp
    row.flags = sum(int(bool(v)) << bit for bit, v in enumerate((
        s.player_turn, s.self_cuffed, s.dealer_cuffed, s.self_recovering, s.dealer_recovering,
        s.self_sawed, s.dealer_sawed, s.stage_won, s.player_dead, s.load_boundary,
        m.using_medicine, m.using_handsaw)))
    for pos, val in m.known_positions:
        if not 0 <= pos < s.shells or val not in (0, 1):
            raise ValueError('invalid remembered positions')
        row.known_mask |= 1 << pos
        row.live_mask |= val << pos
    row.known = -1 if m.known_shell is None else m.known_shell
    row.target = TARGETS.index(m.target)
    row.cigs = (m.previous_scan_cigs_count if m.previous_scan_cigs_count is not None
                else -1 if m.previous_scan_cigs is None else int(m.previous_scan_cigs))
    for dst, bag, delta, quota in (
            (row.mine, s.my_items, row.my_delta, getattr(s, 'my_quota', ())),
            (row.theirs, s.dealer_items, row.dealer_delta, getattr(s, 'dealer_quota', ()))):
        for name, number in bag:
            dst[INDEX[name]] = number
        if quota:
            for i, num in enumerate(quota):
                delta[i] = num - dst[i]
    row.n, row.count = s.shells, len(s.beliefs)
    for i, seq in enumerate(s.beliefs):
        n = 0
        for x in seq:
            n = 2*n + x
        row.sequences[i] = n


def config(solver, first):
    import search as S
    c = Config()
    c.reserve = solver.reserve_weight
    c.unit_p, c.unit_d = S.PLAYER_ITEM_UNIT, S.DEALER_ITEM_UNIT
    c.hp_unit, c.dhp_unit = S.PLAYER_HP_UNIT, S.DEALER_HP_UNIT
    tables = {'flat': (dict.fromkeys(ITEMS, 1.), 1.), 'typed': (S.ITEM_UNIT_VALUE, S.MEAN_ITEM_VALUE),
              'measured': (S.MEASURED_ITEM_SHAPE, S.MEASURED_SHAPE_MEAN),
              'measured_level': (S.MEASURED_ITEM_VALUE, S.MEAN_ITEM_VALUE)}
    prices, c.mean = tables[solver.item_value_model]
    for i, name in enumerate(ITEMS):
        c.prices[i] = prices[name]
        c.deal[i] = S.expected_dealt_items(i)-S.UNCAPPED_DEAL
    c.max_hp, c.dealer_max_hp = first.max_hp, first.dealer_max_hp
    c.stage, c.load = first.stage, first.load
    c.repeat_n, c.repeat_draw = getattr(first, 'repeat_shells', 0), getattr(first, 'repeat_draw', 0)
    if getattr(solver, 'continuation', None) is not None:
        c.stage = 1 if solver.bank_on_win else solver.stage_index
        c.load, c.repeat_n, c.repeat_draw = 1, 0, 0
    c.fold = solver.fold_actions if solver.dealer_turn_model == 'folded' else 0
    c.fold_shells, c.fold_items = S.FOLD_MAX_SHELLS, S.FOLD_MAX_DEALER_ITEMS
    c.option, c.deal_on = solver.defer_option_model == 'option', solver.reload_deal_model == 'expected'
    c.quota = bool(getattr(first, 'my_quota', ()))
    c.filter_inert = getattr(solver, 'filter_inert', True)
    c.clear_win = solver.clear_after_win or solver.bank_on_win
    c.memo_limit, c.node_limit = solver.memo_limit, solver.max_nodes
    c.deep = solver.engine == 'deep'
    c.max_groups = min(2600000 if c.deep else 1600000, max(200000, 20*solver.max_nodes))
    return c


def create(solver, group, actions, max_depth):
    if solver.engine == 'python':
        return None
    if solver.engine == 'auto' and os.getenv('BUCKSHOT_ENGINE', '').lower() == 'python':
        solver.engine_note = 'BUCKSHOT_ENGINE=python'
        return None
    try:
        if (solver.mode != 'public' or solver.dealer_order_model != 'uniform'
                or solver.dealer_skip_model != 'counted' or solver.fold_actions > 30
                or solver.boundary_lookahead != 'off' or solver.star_pruning != 'off'
                or solver.star_order or solver.stop_when_root_settled
                or not 1 <= max_depth <= 100 or not 1 <= len(group) <= 32768):
            raise ValueError('unsupported search settings')
        return NativeSearch(solver, group, actions)
    except (AttributeError, ValueError, OSError, KeyError) as exc:
        if solver.engine in ('native','deep'):
            raise ValueError('Native search unavailable: ' + str(exc)) from exc
        solver.engine_note = str(exc)
        return None


def horizon(group):
    """A transition spends an item, consumes a slot, or does both."""
    state = next(iter(group))[1]
    return state.shells + sum(n for _, n in state.my_items) + sum(n for _, n in state.dealer_items)


def worker_count(depth, actions):
    # Keep short searches on one core. The large shared index is useful
    # only on the tail, and the service should leave room for the game.
    cpus = os.cpu_count() or 1
    return min(len(actions), max(1, cpus-2), 13 if depth >= 22 else 10 if depth >= 20 else 5 if depth >= 18 else 1)


def resource_check(cancelled):
    """Poll for cancellation and leave room for other apps on the Windows host."""
    if os.name != 'nt':
        return cancelled
    status = (U * 8)()
    status[0] = ct.sizeof(status)
    last = 0.

    def check():
        nonlocal last
        if cancelled():
            return 1
        now = time.perf_counter()
        if now-last > .05:
            last = now
            # MEMORYSTATUSEX starts with two DWORDs, followed by total
            # and available physical bytes. Use a fresh size on every call.
            status[0] = ct.sizeof(status)
            if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)) and status[2] < (512 << 20):
                return REASONS.index('memory_limit')
        return 0
    return check


class NativeSearch:
    def __init__(self, solver, group, actions, *, remaining=None):
        self.lib = library()
        self.handle = ct.c_void_p()
        self.actions = (I*len(actions))(*map(encode, actions))
        self.stats = Stats()
        self.cancel = Cancel(solver.cancelled if remaining is None else resource_check(solver.cancelled))
        self.boundary_error = None
        self.fn = BoundaryFn()
        boundary = getattr(solver, 'native_boundary', None)
        if boundary is not None:
            errors = []
            def evaluate(*args):
                try:
                    return float(boundary(*args))
                except Exception as e:
                    errors.append(e)
                    return math.nan
            self.boundary_error = errors
            self.fn = BoundaryFn(evaluate)
        rows = (Input*len(group))()
        for i, values in enumerate(group):
            pack(rows[i], *values)
        self.inputs = rows
        self.horizon = horizon(group)
        c = config(solver, next(iter(group))[1])
        # Use reduced integer weights for long, initially uniform trees.
        # Keep arbitrary priors on the original decimal posterior path.
        self.integer_weights = bool(len(group)==1 and c.fold<=6 and c.fold_shells<=5 and
                                    getattr(solver, 'integer_weights', self.horizon>=20))
        c.integer_weights = self.integer_weights
        if remaining is not None:
            c.node_limit = remaining
        self.model = getattr(solver, 'native_model', None)
        self.supports_exact = not (c.quota or boundary) and (
            self.model is None or self.model.mode == 3)
        if self.model is not None:
            c.forecast = ct.pointer(self.model)
        code = self.lib.bs_create(ct.byref(c), rows, len(rows), self.cancel, self.fn, ct.byref(self.handle))
        if code:
            raise ValueError('Native initialization: ' + REASONS[code])

    def close(self):
        if self.handle:
            self.lib.bs_destroy(self.handle)
            self.handle = None

    def ledger(self,action):
        values=(D*10)()
        if self.lib.bs_ledger(self.handle,encode(action),values,len(values))!=len(values):
            raise RuntimeError('Native resource trace failed')
        return list(values)

    def features(self):
        result = (D*FEATURES)()
        if self.lib.bs_features(self.handle,result):
            raise RuntimeError('Native feature export failed')
        return list(result)

    def __del__(self):
        if getattr(self, 'handle', None):
            self.close()

    def layer(self, solver, actions, depth, *, exact=False, workers=1):
        # Large requests also build a short fallback before the full pass.
        # The same deadline covers both, including the scheduling hint.
        if self.horizon>=14 and (exact or depth>=3):
            with timed_search():
                return self._layer(solver, actions, depth, exact, workers)
        return self._layer(solver, actions, depth, exact, workers)

    def _layer(self, solver, actions, depth, exact, workers):
        from search import BudgetExceeded
        out = (Result*len(actions))()
        if exact:
            if depth < self.horizon or not self.supports_exact:
                raise ValueError('Full search requires sufficient depth and standard public valuation')
            code = self.lib.bs_exact(self.handle, self.inputs, len(self.inputs), self.actions,
                                     len(actions), solver.deadline-time.perf_counter(), out,
                                     ct.byref(self.stats), workers)
        else:
            code = self.lib.bs_layer(self.handle, depth, self.actions, len(actions),
                                     solver.deadline-time.perf_counter(), out, ct.byref(self.stats))
        st = self.stats
        solver.nodes, solver.hits, solver.cutoffs = st.nodes, st.hits, st.cutoffs
        solver.world_transitions, solver.branch_cache_hits, solver.folded_turns = st.worlds, st.branches, st.folds
        solver.native_stats = {key: getattr(st, key) for key, _ in st._fields_}
        if self.boundary_error:
            raise self.boundary_error[0]
        if code in (1, 2, 3, 4):
            solver.stop_reason = REASONS[code]
            raise BudgetExceeded
        if code:
            raise RuntimeError('Native layer failed: ' + REASONS[code])
        return {action_key(a): row.triple() for a, row in zip(actions, out)}, ()

    def proof(self, solver, actions, *, remaining=None):
        seconds = max(solver.FORCE_SURVIVE_FLOOR, min(solver.FORCE_SURVIVE_SECONDS,
                      solver.FORCE_SURVIVE_SHARE*solver.seconds))
        if remaining is not None:
            seconds = min(seconds, remaining)
        out, visits = (I*len(actions))(), I()
        start = time.perf_counter()
        code = self.lib.bs_proof(self.handle, self.actions, len(actions), seconds,
                                 solver.FORCE_SURVIVE_NODES, out, ct.byref(visits))
        solver.survival_stats = dict(proven=sum(out) if not code else 0, actions=len(actions),
            nodes=visits.value, seconds=round(time.perf_counter()-start, 3),
            budget=round(seconds, 3), complete=not code, reason=REASONS[code])
        return {} if code else {action_key(a): bool(x) for a, x in zip(actions, out)}

    def publish(self, solver, group, actions, best, depth):
        """Only export root observations and one already-searched deterministic continuation."""
        if not depth or solver.cancelled():
            return
        from search import BudgetExceeded
        saved = solver.deadline, solver.max_nodes, solver.stop_reason
        solver.deadline = time.perf_counter()+.25
        solver.max_nodes = solver.nodes+1
        try:
            steps = (Line*8)()
            n = self.lib.bs_preview(self.handle, encode(best), steps)
            g, a = group, best
            for i in range(n+1):
                branches = solver.branch(g, a)
                if len(branches) != 1 or i == n:
                    break
                g = branches[0][1]
                depth -= 1
                a = decode(steps[i].action)
                if a not in solver.actions(g):
                    raise RuntimeError('Invalid native continuation')
                solver.policy[g, depth] = a
                solver._report(g, a, depth, steps[i].q.triple())
            for action in actions:
                solver.branch(group, action)
        except BudgetExceeded:
            pass  # branch labels are diagnostics only
        finally:
            solver.deadline, solver.max_nodes, solver.stop_reason = saved

