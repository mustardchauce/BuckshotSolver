from pathlib import Path
import os,sys,subprocess,threading,secrets
from unittest.mock import patch
import psutil
from lab import __version__
from lab.policy import service
import native_backend as nb
import server
from build_mod import build

ROOT=Path(__file__).resolve().parent

def initialize():
    for name in ('lab.neural.build','lab.policy.build'):
        subprocess.run([sys.executable,'-B','-m',name],cwd=ROOT,check=True)
    (ROOT/'replays').mkdir(exist_ok=True)
    with service.active() as info:
        print('BuckshotSolver', __version__,info['native_build'],'OK')

def launch(test=False):
    exe=build()
    instance=exe.parent/'profile'
    instance.mkdir(exist_ok=True)
    (exe.parent/'override.cfg').write_text('[application]\nconfig/use_custom_user_dir=true\nconfig/custom_user_dir_name="BuckshotSolverOffline"\n',encoding='utf8')
    token=secrets.token_hex(20)
    class Local(server.Handler):
        def dispatch(self,func):
            self.connection.settimeout(30)
            if self.headers.get('Origin') or not self.path.startswith('/'+token+'/'):
                self.send_error(403)
                return
            self.path=self.path[len(token)+1:]
            func()
        def do_GET(self):
            self.dispatch(super().do_GET)
        def do_POST(self):
            self.dispatch(super().do_POST)
        def log_message(self,*args):
            pass
    with service.active(), patch.object(nb,'worker_count',lambda *args:1), server.ThreadingHTTPServer(('127.0.0.1',0),Local) as listener:
        th=threading.Thread(target=listener.serve_forever,daemon=True)
        th.start()
        try:
            opts=['--max-fps','60']
            url=f'http://127.0.0.1:{listener.server_port}/{token}/solve'
            env=dict(os.environ,APPDATA=str(instance),LOCALAPPDATA=str(instance),
                     SOLVER_ENDPOINT=url,SOLVER_RELEASE=__version__)
            if test:
                opts=['--headless','--audio-driver','Dummy','--script',(ROOT/'mod/validate.gd').as_posix()]
            log=exe.parent/'game-session.log'
            print(f'BuckshotSolver {__version__} | Offline | F8 panel | F9 stop automatic play | Keep this window open.',flush=True)
            with log.open('wb') as stream:
                r=subprocess.run([str(exe),*opts],env=env,cwd=exe.parent,stdout=stream,stderr=stream,timeout=50 if test else None)
            if r.returncode:
                raise RuntimeError(f'Game exit {r.returncode}. See {log}')
            if test:
                text=log.read_text(encoding='utf8',errors='replace')
                gp=instance/'BuckshotSolverOffline/logs/godot.log'
                if gp.is_file():text+='\n'+gp.read_text(encoding='utf8',errors='replace')
                if 'SCRIPT ERROR' in text or 'SOLVER_GODOT_TESTS_PASSED' not in text:
                    raise RuntimeError('Panel self-test failed. See '+str(log)+' and '+str(gp))
                print('Offline overlay validated')
        finally:
            listener.shutdown()
            th.join(timeout=3)

if __name__=='__main__':
    if os.name!='nt':
        raise SystemExit('The interactive launcher is designed for Windows x64.')
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    initialize()
    launch('--check' in sys.argv)
