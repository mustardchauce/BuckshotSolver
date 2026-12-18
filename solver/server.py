"""Local-only solver service. No game state is sent to the Internet."""
import argparse, json, time, gc, os, ctypes
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import threading
import hashlib,uuid
import native_build
from search import from_request, solve_request
from public_tracker import PublicTracker, PublicTrackingError
from plan_cache import PlanCache, verify_reuse
from collections import OrderedDict
tracker=PublicTracker()
plans=PlanCache()
cancelled_jobs=OrderedDict()
cancel_guard=threading.Lock()
solve_lock=threading.Lock()
cancel_event=threading.Event()
active={}
# Live view of the search that is running right now (10/A4). `on_iteration` already publishes one
# row per completed iterative-deepening layer -- it used to go only to the diagnostics file, so a
# client that wanted to act before the budget ran out had nothing to read. This keeps the LAST
# row in memory and serves it from GET /progress, which is what lets the panel show the
# best-so-far candidate and execute it early (POST /cancel + a fresh /solve for the next state)
# instead of waiting out a fixed clock.
progress={}
progress_guard=threading.Lock()
ROOT=Path(__file__).resolve().parents[1]
# Every module that can change an answer must be in here, or the launcher's "is the running
# service current?" check silently passes on stale code. server.py was MISSING from the
# original explicit list, so wiring fixes were invisible to the generation check -- caught
# 2026-09-17 while fixing the `plans.verify_reuse` AttributeError, whose fix lives entirely in
# server.py and therefore did not move the fingerprint at all.
# Sorted glob rather than a hand-written list: a new solver module joins automatically instead
# of being forgotten. tests/test_service_generation.py asserts this covers every solver/*.py.
MODEL_FINGERPRINT_FILES=tuple(sorted(p.name for p in (ROOT/'solver').glob('*.py')))+(
    'buckshot_don/core.py','buckshot_don/strong_rule/planning.py',
    'buckshot_don/strong_rule/opponent_combo.py','buckshot_don/strong_rule/private_belief.py',
    'buckshot_don/strong_rule/context.py')+tuple('native/'+p.name for p in native_build.SOURCES)+tuple(
        'models/'+p.name for p in sorted((ROOT/'solver/models').glob('public_*.json')))
MODEL_FINGERPRINT=hashlib.sha256(b''.join(
    (ROOT/'solver'/name).read_bytes() for name in MODEL_FINGERPRINT_FILES)).hexdigest()[:16]
NATIVE_BUILD = native_build.source_id() if native_build.verify(native_build.target()) else None

def request_cancel(req):
    session=req.get('session');client_id=req.get('client_request_id')
    with cancel_guard:
        if client_id:
            cancelled_jobs[(session,client_id)]=time.monotonic()
            while len(cancelled_jobs)>256:cancelled_jobs.popitem(last=False)
        if session==active.get('session') and (not client_id or client_id==active.get('client_request_id')):cancel_event.set()

def was_cancelled(req):
    with cancel_guard:
        at=cancelled_jobs.get((req.get('session'),req.get('client_request_id')))
        return at is not None and time.monotonic()-at<120

def note_iteration(row,meta=None):
    """Publish one completed layer for GET /progress, and remember when it last improved.

    `improved_at` is deliberately separate from `updated`: a layer that reproduces the previous
    ranking (which is exactly what the later layers of a nearly-solved chamber do) must not look
    like progress. The panel shows the age of the last real improvement, so the `stall_seconds`
    budget and what the user sees mean the same thing.
    """
    with progress_guard:
        previous=progress.get('iteration') or {}
        incumbent=best_row(row)
        progress['iteration']=row
        progress['updated']=time.monotonic()
        if meta:progress['meta']=dict(meta)
        if incumbent is not None:
            old=best_row(previous)
            if old is None or incumbent['score']>old['score']+1e-6:
                progress['improved_at']=time.monotonic()
            progress['incumbent']=incumbent

def best_row(iteration):
    """Use the solver's tie break for live progress and the post-proof pick at completion."""
    ranking=(iteration or {}).get('ranking') or []
    if iteration and iteration.get('action'):
        row=iteration
    elif ranking:
        picked=iteration.get('incumbent_action')
        row=next((r for r in ranking if r.get('action')==picked), None)
        if row is None:row=max(ranking,key=lambda r:r.get('score') or 0.0)
    else:return None
    return {'action':row.get('action'),'score':row.get('score'),
        'plan_cost':row.get('plan_cost'),'probabilities':row.get('probabilities')}

def progress_status():
    """GET /progress: what the running search has found so far, and whether it is still going."""
    with progress_guard:
        row=dict(progress)
    iteration=row.get('iteration') or {}
    meta=row.get('meta') or {}
    now=time.monotonic()
    improved=row.get('improved_at')
    return {'status':'ready','service':'buckshot-solver','api_version':3,
        'model_fingerprint':MODEL_FINGERPRINT,'pid':os.getpid(),
        'search_active':solve_lock.locked(),
        'session':meta.get('session'),'client_request_id':meta.get('client_request_id'),
        'revision':meta.get('revision'),'request_id':meta.get('request_id'),
        'elapsed_s':round(now-meta['started'],2) if meta.get('started') else None,
        'depth':iteration.get('depth'),'nodes':iteration.get('nodes'),
        'layer_ms':iteration.get('elapsed_ms'),'ranking':iteration.get('ranking'),
        'incumbent':row.get('incumbent'),
        'improved_age_s':round(now-improved,2) if improved else None,
        'stall_seconds':meta.get('stall_seconds'),
        'stop_reason':meta.get('stop_reason'),'done':bool(meta.get('finished')),
        'result':row.get('result')}

def record(data):
    data=dict(data,time=time.time())
    with (ROOT/'replays'/'service-diagnostics.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(data,ensure_ascii=False)+'\n')

def restore_replays():
    restored=0
    for path in sorted((ROOT/'replays').glob('[0-9]*.jsonl'))[-12:]:
        try:
            for line in path.read_text(encoding='utf8').splitlines():
                try:
                    row=json.loads(line)
                    req=row.get('snapshot')
                    if req and req.get('mode')=='public':tracker.prepare(req);restored+=1
                except (ValueError,TypeError,KeyError):continue
        except OSError:continue
    return restored


def memory_status(pid=None):
    rss=None
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('peak','rss','paged_peak','paged','nonpaged_peak','nonpaged','pagefile','pagefile_peak')]
        counters=Counters();counters.cb=ctypes.sizeof(counters)
        ctypes.windll.kernel32.GetCurrentProcess.restype=wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
        handle=ctypes.windll.kernel32.GetCurrentProcess()
        if pid:
            ctypes.windll.kernel32.OpenProcess.restype=wintypes.HANDLE
            handle=ctypes.windll.kernel32.OpenProcess(0x410,False,int(pid))
        if handle:
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(counters),counters.cb):rss=round(counters.rss/1048576,1)
            if pid:
                ctypes.windll.kernel32.CloseHandle.argtypes=[wintypes.HANDLE]
                ctypes.windll.kernel32.CloseHandle(handle)
    return {'rss_mb':rss,'sessions':len(tracker.sessions)}

def status(pid=None):
    memory=memory_status()
    if active and memory['rss_mb'] is not None:
        active['sampled_peak_rss_mb']=max(active.get('sampled_peak_rss_mb',0),memory['rss_mb'])
    memory['game_rss_mb']=memory_status(pid)['rss_mb'] if pid else None
    if os.name=='nt':
        from ctypes import wintypes
        class GlobalMemory(ctypes.Structure):
            _fields_=[('length',wintypes.DWORD),('load',wintypes.DWORD)]+[(name,ctypes.c_ulonglong) for name in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
        m=GlobalMemory();m.length=ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            memory.update(total_mb=round(m.total/1048576,1),available_mb=round(m.available/1048576,1),system_percent=m.load)
    job=dict(active)
    # `pid` and `model_fingerprint` are here for the LAUNCHER, not for the game: a service
    # keeps answering on port 28360 forever, so without these two a restart silently reuses a
    # process loaded with older code. Launch.ps1 compares the fingerprint against the workspace
    # and restarts the stale listener; measured 2026-09-17, the running service had been up
    # since 15:49 while solver/search.py changed at 21:36 -- six hours of stale answers, and
    # re-running Start.cmd did nothing because the port was already bound.
    return {'status':'ready','service':'buckshot-solver','api_version':3,'memory':memory,
        'native_build':NATIVE_BUILD,'auto_disabled':os.getenv('BUCKSHOT_ENGINE','').lower()=='python',
        'pid':os.getpid(),'model_fingerprint':MODEL_FINGERPRINT,
        'search_active':solve_lock.locked(),'search_elapsed':round(time.perf_counter()-job.get('started',time.perf_counter()),1)}

def release_memory():
    # Keep posterior hypotheses: dropping these would destroy observed knowledge.
    collected=gc.collect()
    trimmed=False
    if os.name=='nt':
        from ctypes import wintypes
        ctypes.windll.kernel32.GetCurrentProcess.restype=wintypes.HANDLE
        ctypes.windll.psapi.EmptyWorkingSet.argtypes=[wintypes.HANDLE]
        trimmed=bool(ctypes.windll.psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess()))
    return dict(memory_status(),collected=collected,trimmed=trimmed,tracking_preserved=True)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/progress':
            return self.respond(200,progress_status())
        try:pid=int(parse_qs(urlparse(self.path).query).get('game_pid',['0'])[0]) or None
        except ValueError:pid=None
        self.respond(200,status(pid))
    def do_POST(self):
        if self.path=='/memory/release':
            if not solve_lock.acquire(False):return self.respond(409,{'error':'Search active; stop it before releasing memory'})
            try:return self.respond(200,release_memory())
            finally:solve_lock.release()
        locked=False
        req={}
        request_id=uuid.uuid4().hex
        started=time.perf_counter()
        finish={'request_id':request_id,'model_fingerprint':MODEL_FINGERPRINT,'status':'error'}
        log_public=False
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=2097152:raise ValueError('Invalid request size')
            req=json.loads(self.rfile.read(n))
            if not isinstance(req,dict):
                req={}
                raise ValueError('Request must be an object')
            if self.path=='/cancel':
                request_cancel(req)
                return self.respond(200,{'cancel_requested':True})
            if self.path!='/solve':return self.respond(404,{'error':'not found'})
            locked=solve_lock.acquire(False)
            if not locked:return self.respond(409,{'error':'Solver busy'})
            cancel_event.clear()
            active.update(session=req.get('session'),client_request_id=req.get('client_request_id'),started=time.perf_counter())
            if was_cancelled(req):cancel_event.set()
            finish.update(session=req.get('session'),revision=req.get('revision'),memory_before=memory_status())
            log_public=req.get('mode','public')=='public'
            public_req={k:v for k,v in req.items() if k!='hidden'}
            if log_public:record({'snapshot':public_req,'request_id':request_id,'model_fingerprint':MODEL_FINGERPRINT})
            tracking_started=time.perf_counter()
            solver,group,tracking=tracker.prepare(req)
            if req.get('reset_tracking'):
                # A rebuilt session must not be served from the plans that were stored for the
                # beliefs it just replaced.
                plans.entries.pop(str(req.get('session')),None)
            finish['tracking_ms']=round((time.perf_counter()-tracking_started)*1000,2)
            solver.cancelled=cancel_event.is_set
            # Publish the live incumbent for GET /progress (10/A4). Public mode still also logs
            # every layer to the diagnostics file, unchanged.
            meta={'session':req.get('session'),'client_request_id':req.get('client_request_id'),
                'revision':req.get('revision'),'request_id':request_id,
                'started':time.monotonic(),'stall_seconds':solver.stall_seconds,'finished':False}
            with progress_guard:
                progress.clear()
                progress['meta']=dict(meta)
            def publish(row):
                note_iteration(row,meta)
                if log_public:record({'search_iteration':row,'request_id':request_id,'session':req.get('session'),'revision':req.get('revision')})
            solver.on_iteration=publish
            if cancel_event.is_set():
                finish['status']='cancelled'
                return self.respond(409,{'error':'Search cancelled'})
            result=plans.reuse(req,group)
            reused=result is not None
            rejected=False
            depth_cap=min(100,max(1,int(req.get('max_depth',20))))
            # `verify_reuse` is a MODULE-LEVEL function in plan_cache, not a PlanCache method.
            # Calling it as `plans.verify_reuse(...)` raised AttributeError on every reuse hit,
            # which the broad `except Exception` below turned into an HTTP 500 -- so the game
            # got an error instead of an answer whenever a stored plan matched. The unit tests
            # never caught it because they `from plan_cache import verify_reuse` directly, and
            # the smoke test never hit a cache hit (a fresh session always misses).
            # tests/test_service_wiring.py now drives the real handler twice on one session.
            if reused and not verify_reuse(solver,group,result,depth_cap):
                # The short check rejected the stored score or its fully
                # resolved risk ordering. Drop it and search properly. The
                # rejection is recorded so the replay shows the plan was refused, not reused.
                record({'plan_reuse_rejected':{'session':req.get('session'),
                    'revision':req.get('revision'),'plan_step':result.get('plan_step'),
                    'action':result.get('action')}})
                result=None
                reused=False
                rejected=True
                # The verification pass used its own budgets, counters and
                # cache. Keep the tracker's posterior, start the solver fresh.
                solver,_=from_request(req)
                solver.cancelled=cancel_event.is_set
                solver.on_iteration=publish
            if not reused:result=solver.solve(group,depth_cap)
            finish['debug']=result.get('debug')
            # Let a poller that was watching /progress collect the finished answer, whether or
            # not the blocking response is still being read by the client that asked for it.
            with progress_guard:
                progress['meta']=dict(meta,finished=True,
                    stop_reason=(result.get('debug') or {}).get('stop_reason'))
            if cancel_event.is_set():
                finish['status']='cancelled'
                return self.respond(409,{'error':'Search cancelled'})
            result['tracking']=tracking
            result['request_id']=request_id
            result['client_request_id']=req.get('client_request_id')
            result['model_fingerprint']=MODEL_FINGERPRINT
            result['tracking_ms']=finish['tracking_ms']
            result['total_ms']=round((time.perf_counter()-started)*1000,2)
            if not reused:
                # What store() actually did decides what the panel may say next time. Deriving it
                # from `steps.size() > 1` on the client was wrong: on a position whose search
                # never resolved there is no stored plan at all, yet the panel announced a check
                # and then spent the full budget (measured: 28 such cases, median 124 s each,
                # tests/plan_reuse_audit.txt). A refusal is also recorded, so the next audit can
                # read the cause instead of inferring it from the confidence.
                status=plans.store(req,solver,result)
                result['plan_frozen']=(status=='frozen')
                if status=='unresolved':
                    record({'plan_not_frozen':{'session':req.get('session'),'revision':req.get('revision'),
                        'confidence':result.get('confidence'),'steps':len(result.get('steps',[]))}})
                if rejected:
                    # The client was told to expect a check and got a fresh search instead; say so
                    # in the answer rather than leaving the panel to report a plain new result.
                    result['plan_reuse_rejected']=True
            del solver,group
            result['memory']=memory_status()
            finish['status']='completed'
            if log_public:record({'suggestion':result,'session':req.get('session'),'request_id':request_id,'revision':req.get('revision')})
            with progress_guard:
                progress['result']=result
                progress['incumbent']=best_row(result)
                progress['meta']=dict(meta,finished=True,
                    stop_reason=(result.get('debug') or {}).get('stop_reason'))
            self.respond(200,result)
        except PublicTrackingError as e:
            # A tracking conflict is NOT a malformed request: the client's public snapshot and the
            # tracker's reconstruction disagree. It used to fall into the generic 400 below, which
            # the panel could only report as "求解暂停" with no way back into the game.
            # Now the reason travels to the client, the conflict is
            # recorded, and an explicit rebuild is offered -- the tracker still never resets itself.
            finish['error']=str(e)
            record({'tracking_conflict':{'session':req.get('session'),'revision':req.get('revision'),
                'reason':e.reason,'detail':str(e)}})
            self.respond(409,{'error':str(e),'reason':e.reason,'tracking_reset_available':True})
        except (ValueError,TypeError,KeyError) as e:
            finish['error']=str(e)
            record({'error':str(e),'session':req.get('session'),'revision':req.get('revision'),'request_id':request_id})
            self.respond(400,{'error':str(e)})
        except Exception as e:
            finish['error']=type(e).__name__+': '+str(e)
            import traceback
            traceback.print_exc()
            self.respond(500,{'error':type(e).__name__+': '+str(e)})
        finally:
            if locked:
                finish['total_ms']=round((time.perf_counter()-started)*1000,2)
                finish['memory_after']=memory_status()
                finish['sampled_peak_rss_mb']=max(active.get('sampled_peak_rss_mb',0),finish['memory_after']['rss_mb'] or 0,finish.get('memory_before',{}).get('rss_mb') or 0)
                active.clear()
                solve_lock.release()
                if log_public:record({'search_end':finish})
    def respond(self,code,payload):
        data=json.dumps(payload,ensure_ascii=False).encode('utf8')
        self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(data)));self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
    def log_message(self,*args):pass

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=28360)
    args=parser.parse_args()
    print('Restored public checkpoints:',restore_replays(),flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print('Buckshot solver listening on 127.0.0.1:'+str(args.port),flush=True)
    server.serve_forever()
