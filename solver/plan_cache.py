"""Reuse a searched continuation only after public tracking confirms its state.

This cache owns small belief checkpoints and response data, never the search tree.
It does not jump across observation branches, reloads, or changed search settings.
"""
import copy
from collections import OrderedDict
from search import FULL_PASS_AUTO_NODES,Solver,action_key,collapse_group

# A continuation is only worth replaying if the search that produced it actually resolved the
# position. When the recommendation is mostly unresolved its score is largely the depth-cutoff
# heuristic, and candidates can tie exactly, so the follow-on chain is arbitrary rather than a
# plan -- yet every step of it would be served from here without re-searching.
#
# A budget-starved search tied three
# actions at the same score with unresolved=1.0, and its chain read
# INVERTER -> INVERTER -> INVERTER. Flipping the current shell twice restores the original
# belief set, so the second and third inverters were two wasted items; all three were executed
# from this cache with search_performed=false even though a fresh search would have chosen a
# different action entirely.
MIN_PLAN_CONFIDENCE = 0.5

def plan_confidence(result):
    """Fraction of the recommended action's outcome that the search actually resolved."""
    try:return float(result.get('confidence',0.0))
    except (TypeError,ValueError):return 0.0

class PlanCache:
    def __init__(self,limit=12):
        self.entries=OrderedDict()
        self.limit=limit

    @staticmethod
    def signature(req):
        # Model switches are search settings, and the class docstring promises a plan is never
        # replayed across "changed search settings". They were missing here, so two arms of a
        # model A/B that share a budget could be served each other's plan -- e.g. a plan frozen
        # with boundary_lookahead='off' replayed for a 'sample' request, which the caller would
        # then read as a verified plan. Nothing below changes what a plan MEANS; it only stops a
        # plan from crossing between models.
        public = req.get('public') or {}
        return (req.get('mode','public'),req.get('load_id'),float(req.get('seconds',1)),
            int(req.get('max_nodes',30000)),int(req.get('max_depth',20)),
            float(req.get('reserve_weight',0)),bool(req.get('extended_budget',False)),
            bool(public.get('retain_items',False)), public.get('stage'), bool(req.get('bank_on_win',False)),
            public.get('dealer_order_model','uniform'),
            # The world-collapse switch is a search setting in the same sense the model switches
            # above are: it decides which group objects the search caches, and a checkpoint
            # stored on one side of the switch cannot match a group built on the other.
            bool(req.get('collapse_worlds',True)),
            req.get('item_value_model','typed'),req.get('defer_option_model','option'),
            req.get('reload_deal_model','expected'),req.get('dealer_turn_model','folded'),
            req.get('dealer_skip_model','counted'),req.get('front_cap'),
            req.get('fold_actions',6),bool(req.get('optimize_proven_win',True)),
            req.get('boundary_lookahead','off'),req.get('boundary_nodes',1000),
            req.get('boundary_total_nodes',120000),req.get('engine','python'),
            float(req.get('stall_seconds',0) or 0),req.get('exact_chamber'),
            req.get('value_model','linear'))

    @staticmethod
    def same_group(a,b):
        left={(s,m):p for p,s,m in a};right={(s,m):p for p,s,m in b}
        return left.keys()==right.keys() and all(abs(p-right[k])<1e-9 for k,p in left.items())

    def reuse(self,req,group):
        if req.get('force_recompute'):return None
        entry=self.entries.get(req.get('session'))
        if not entry or entry['signature']!=self.signature(req):return None
        history=req.get('history',[])
        if history[:len(entry['history'])]!=entry['history']:return None
        # The checkpoints came out of a Solver, so they hold whatever representation solve()
        # searched -- the collapsed one when the collapse applied.  The incoming group is built
        # by from_request (expanded), so it has to go through the same fold before comparing,
        # otherwise every lookup misses and the plan cache silently stops working.
        projected=Solver.search_group(group)
        merged=collapse_group(projected)
        if merged is not None:projected=merged
        for index,(expected,result) in enumerate(entry['checkpoints']):
            if self.same_group(expected,projected):
                response=copy.deepcopy(result)
                response.update(reused_plan=True,plan_step=index,elapsed_ms=0,nodes=0,cache_hits=1)
                # Whether the step AFTER this one can also be served from the stored chain. The
                # panel shows "verifying the continuation" only when this is true, so it has to
                # mean "a plan exists for the next state" -- not "this answer has several
                # steps", which is what mod/overlay.gd used to key off.
                response['plan_frozen']=(index+1)<len(entry['checkpoints'])
                # Retain the objective for the panel. A verified checkpoint did
                # not perform a new search, so never replay timing or engine flags.
                objective={k:v for k,v in response.get('debug',{}).items()
                           if k in ('stage','clear_after_win','bank_on_win')}
                response['debug']=dict(objective,stop_reason='verified_plan',
                                       search_performed=False,search_worlds=len(projected))
                return response
        return None

    def store(self,req,solver,result):
        """Freeze this continuation, and report what was actually frozen.

        The return value exists for the CLIENT (via solver/server.py -> `plan_frozen`), because
        the panel cannot tell from an answer whether a plan was stored: mod/overlay.gd used to
        derive "verifying the continuation" from `steps.size() > 1`, and on a position whose
        search never resolved that label promised a check that could not happen, then ran the
        full budget anyway. Measured over the whole corpus (tests/plan_reuse_audit.txt,
        2026-09-19): 1076 displayed continuation checks, 82 of them followed by a full search --
        28 of those because store() had refused to freeze, at a median 124 s of budget each.

          'frozen'          -- a continuation is stored; the next step can be served from it
          'unresolved'      -- the search never resolved the recommendation (MIN_PLAN_CONFIDENCE)
          'no_continuation' -- nothing later to serve (observation / budget / limit stop)
          'no_session'      -- no session key to store the entry under
        """
        session=req.get('session')
        if not session:return 'no_session'
        # Refuse to freeze a continuation that the search never resolved; see
        # MIN_PLAN_CONFIDENCE. Any earlier entry for this session is left alone: reuse()
        # re-checks the signature and the history prefix, so it cannot be served for a state
        # it was not built from.
        if plan_confidence(result)<MIN_PLAN_CONFIDENCE:
            return 'unresolved'
        checkpoints=[]
        for index,(group,action,depth) in enumerate(solver.preview_entries):
            if index==0:response=copy.deepcopy(result)
            else:
                key=(group,action_key(action),depth)
                # The search caches are LRU-bounded, so a checkpoint may have been evicted
                # by the time the plan is stored; stop the chain instead of raising.
                score=solver.q_values.get(key)
                if score is None:break
                response={k:copy.deepcopy(result[k]) for k in ('mode','objective','limitations','plan_stop')}
                response['value_model']=result.get('value_model','linear')
                response.update(action=action,steps=result['steps'][index:],depth=depth,worlds=len(group),
                    debug={k:result.get('debug',{}).get(k) for k in ('engine','engine_note','stage','clear_after_win','bank_on_win')},
                    score=round(score,5),plan_cost=solver.q_costs.get(key,0),
                    probabilities=solver.probability_report(solver.q_outcomes.get(key,(0.,0.,0.,1.)),action,use_proof=False),ranking=[],
                    budget_hit=result['budget_hit'],elapsed_ms=0,nodes=0,cache_hits=0)
            response['source_search']={'elapsed_ms':result['elapsed_ms'],'depth':result['depth'],
                'nodes':result['nodes'],'action':result['action'],'request_id':result.get('request_id')}
            # Transport/telemetry belongs to the current request, not the cached one.
            for key in ('tracking','memory','request_id','client_request_id','tracking_ms','total_ms'):response.pop(key,None)
            checkpoints.append((group,response))
        self.entries[session]={'signature':self.signature(req),'history':copy.deepcopy(req.get('history',[])),
            'checkpoints':checkpoints}
        self.entries.move_to_end(session)
        while len(self.entries)>self.limit:self.entries.popitem(last=False)
        return 'frozen' if len(checkpoints)>1 else 'no_continuation'


# A reused plan is a stored answer for this exact state, so it is served without re-deriving
# anything -- and nothing has re-checked it since it was stored. That is fine while the plan is
# right, and silently wrong when it is not.
#
# Example (4/4 HP + 1 cigarette, dealer holding only two inverters,
# 5-shell chamber with 2 live): the stored plan answered SHOOT:OPPONENT and the driver executed
# it, while a fresh search on the very same state rates MAGNIFIER 96.08 against 86.08 -- a
# ten-point miss, with win 0.95 against 0.79, far outside the 0.69-point indifference band. The
# reused response carries search_performed=false, so the replay does not even show that nothing
# was recomputed.
#
# So a reuse has to survive one cheap fresh search. A fully resolved
# search can also check the risk ordering inside the indifference band.
# The budget is deliberately tiny
# (sub-second on the recorded corpus) because this is a rejection test, not a decision: it is
# only allowed to say "the stored answer is clearly worse", never to pick a new action itself.
REUSE_CHECK_SECONDS = 1.0
REUSE_CHECK_NODES = 20000


def verify_reuse(solver, group, result, max_depth):
    """True when a short fresh search still rates the stored action as near-best.

    A checkpoint follows an interior score-maximizing policy. The panel
    orders a close set of root actions by risk first. If the short check
    completely resolves all outcomes, require the same root choice. On a
    truncated pass only reject choices outside the existing score band.
    The verifier never selects a replacement itself.

    Fail-open on any problem with the check itself: if the verification cannot run, keep the
    old behaviour rather than turning a diagnostic into a behaviour change.
    """
    wanted = action_key(result.get('action') or {})
    keep_seconds, keep_nodes = solver.seconds, solver.max_nodes
    preserve_full = (getattr(solver, 'engine', None) == 'auto'
                     and getattr(solver, 'exact_chamber', False) is None
                     and keep_nodes >= FULL_PASS_AUTO_NODES)
    try:
        # Lowering the node cap must not also turn a high-budget
        # request into a slower iterative search on the same state.
        if preserve_full:
            solver.exact_chamber = True
        solver.seconds = min(keep_seconds, REUSE_CHECK_SECONDS)
        solver.max_nodes = min(keep_nodes, REUSE_CHECK_NODES)
        scores, choice = solver.score_actions(group, max_depth, with_choice=True)
    except Exception:
        return True
    finally:
        solver.seconds, solver.max_nodes = keep_seconds, keep_nodes
        if preserve_full:
            solver.exact_chamber = None
    if choice is not None:
        return wanted == choice
    if not scores:
        return True
    # solve() publishes round(score, 5); round here too so the band comparison is against exactly
    # the numbers the old implementation compared.
    scores = {key: round(value, 5) for key, value in scores.items()}
    best = max(scores.values())
    width = Solver.band_width(best)
    if wanted in scores:
        return best - scores[wanted] <= width
    # The stored action is not even a candidate any more.
    return False
