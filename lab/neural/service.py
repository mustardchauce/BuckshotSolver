"""Dedicated opt-in service. The normal Start.cmd and server.py stay unchanged.

Only existing public continuation requests use these weights. A non-matching
package, an unexpected kernel or an incompatible score scale is an error.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import math
import os
import sys
from . import BASE,HERE,ROOT,build,model
from .. import batch
import continuation as ct
import public_tracker as tracker
import search
import server

PACKAGE=ROOT/'lab/models/public_neural.json'
BASE_REBASE=tracker.rebase
BASE_STATUS=server.status
BASE_FINGERPRINT=server.MODEL_FINGERPRINT


def corrected_rebase(group,initial,public,predictor,cleared,model=None):
    """Carry only a public previous-scan count across the uniform-order reset.

    As in lab.continuity, retained cigarettes were on the table already.
    Only newly announced copies append to the last scan. A clear discards
    that scan. Do not carry any ordered inventory or hidden chamber memory.
    """
    result=BASE_REBASE(group,initial,public,predictor,cleared,model)
    order=search.DEFAULT_DEALER_ORDER_MODEL if model is None else model
    if cleared or order!='uniform':return result
    extra=set()
    for _,state,memory in group:
        held=dict(state.dealer_items).get('CIGARETTE',0)
        prior=memory.previous_scan_cigs_count
        extra.add((held if prior is None else prior)-held)
    if len(extra)!=1:
        raise tracker.PublicTrackingError('ambiguous_scan','Public scan counter is ambiguous')
    delta=extra.pop()
    if not delta:return result
    rows=[]
    for p,state,memory in result:
        count=memory.previous_scan_cigs_count+delta
        if count<0:
            raise tracker.PublicTrackingError('invalid_scan','Inconsistent public scan after a reload')
        rows.append((p,state,memory.replace(previous_scan_cigs_count=count,previous_scan_cigs=count>0)))
    return search.canonical(rows)


def read_package(filename=PACKAGE):
    path=Path(filename).resolve()
    doc=batch.read(path)
    if (doc.get('schema')!='public-play-neural-1' or doc.get('base')!=BASE_FINGERPRINT or
        doc.get('model')!=Path(doc.get('model','')).name):
        raise ValueError('Incompatible neural model package for this build')
    weights=(path.parent/doc['model']).resolve()
    if weights.parent!=path.parent or weights.suffix!='.npz':raise ValueError('invalid model filename')
    if model.digest(weights)!=doc['sha256']:raise ValueError('Neural parameter checksum mismatch')
    m=model.load(weights,doc['sha256'])
    if not isinstance(m,model.Neural):raise ValueError('expected neural boundary')
    kernel=build.identity()
    if kernel['source_id']!=doc['kernel']:raise ValueError('kernel generation mismatch')
    if not math.isfinite(doc['display_carry']) or abs(doc['display_carry'])>1.:
        raise ValueError('invalid display calibration')
    if os.getenv('BUCKSHOT_ENGINE','').lower()=='python':
        raise RuntimeError('Neural evaluation requires native mode. BUCKSHOT_ENGINE is set to python')
    # Include the base fingerprint, all code changing in-game answers, the
    # actual parameter hash and the exact native binary in the service id.
    h=sha256()
    for f in (path,HERE/'service.py',HERE/'model.py',HERE/'build.py',HERE/'__init__.py',HERE/'neural.hpp'):
        h.update(f.read_bytes())
    h.update(kernel['sha256'].encode())
    details=dict(model_fingerprint=h.hexdigest()[:16],value_generation='neural',native_build=kernel['source_id'],
                 weights=doc['sha256'],display_carry=doc['display_carry'],model=doc['model'])
    return m,details


@contextmanager
def active(filename=PACKAGE):
    m,info=read_package(filename)
    def live_status(pid=None):return dict(BASE_STATUS(pid),**info)
    # A service runs a single generation until shutdown. Changing only the
    # display-odds adjustment here cannot affect the ranking or the proof.
    with model.active(m),patch.object(ct,'_CARRY_ODDS',math.exp(info['display_carry'])), \
            patch.object(tracker,'rebase',corrected_rebase), \
            patch.multiple(server,MODEL_FINGERPRINT=info['model_fingerprint'],NATIVE_BUILD=info['native_build'],
                           status=live_status):
        yield info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',help='verify the model and kernel without starting a listener')
    p.add_argument('--port',type=int,default=28360)
    p.add_argument('--package',type=Path,default=PACKAGE)
    a=p.parse_args()
    with active(a.package) as info:
        if 'torch' in sys.modules:raise RuntimeError('training dependency in service process')
        if a.check:
            print(json.dumps(info,sort_keys=True),flush=True)
            return
        print(json.dumps(info,sort_keys=True),flush=True)
        with server.ThreadingHTTPServer(('127.0.0.1',a.port),server.Handler) as listener:
            print('Restored public checkpoints',server.restore_replays(),flush=True)
            print('Neural solver ready on loopback port',listener.server_port,flush=True)
            listener.serve_forever()


if __name__=='__main__':main()
