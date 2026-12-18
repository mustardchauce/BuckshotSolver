"""Inference and release-format conversion. No PyTorch, private sequence or ledger."""
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import ctypes
import math
import os
import json
import numpy as np

from . import BASE,MODELS
from . import build
from .. import batch
import continuation as ct
import native_backend as nb

ACTS=['silu','relu','tanh','softsign']
VERSION='boundary-mlp-1'
SIZE=1470


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def bundle(files,path,weights=None,calibration=None,info=None):
    """One or more MLPs mixed on log odds. Validate data before exposing pointers."""
    if weights is None:weights=[1/len(files)]*len(files)
    if calibration is None:calibration=[[1.,0.]]*3
    mats=[]
    desc=[]
    for f,a in zip(files,weights,strict=True):
        with np.load(f,allow_pickle=False) as data:
            tag=str(data['act'])
            h,k=data['w'].shape
            for key,shape in [('table',(SIZE,h)),('w',(h,k)),('b',(k,)),('out',(k,)),('base',(1,))]:
                if data[key].shape!=shape:raise ValueError('unexpected weights')
                mats.append(np.asarray(data[key],dtype=np.float64).ravel())
        desc.append([h,k,ACTS.index(tag),float(a)])
    header=dict(version=VERSION,base=digest(ct.PATH),networks=desc,calibration=calibration,
        sources={str(i):[f.name,digest(f)] for i,f in enumerate(files)},info=info or {})
    raw=np.concatenate(mats)
    validate(header,raw)
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,params=raw,meta=batch.dump(header))
    os.replace(tmp,path)
    return header


def validate(header,raw):
    if header['version']!=VERSION or header['base']!=digest(ct.PATH):
        raise ValueError('incompatible base')
    desc=header['networks']
    if not 1<=len(desc)<=8:raise ValueError('invalid ensemble')
    total=0
    for h,k,i,w in desc:
        if (any(type(x)!=int for x in (h,k,i)) or not 1<=h<=128 or
                not 1<=k<=64 or i not in range(4) or not 0<=w<=1.):
            raise ValueError('invalid shape')
        total+=(SIZE+k)*h+2*k+1
    if abs(sum(v[3] for v in desc)-1)>1e-8:raise ValueError('ensemble weights must sum to one')
    cal=np.asarray(header['calibration'],dtype=np.float64)
    if cal.shape!=(3,2) or not np.isfinite(cal).all() or np.max(np.abs(cal))>8 or np.min(cal[:,0])<=0:
        raise ValueError('invalid calibration')
    if (raw.dtype!=np.float64 or raw.shape!=(total,) or not np.isfinite(raw).all()
        or np.abs(raw).max()>500):raise ValueError('invalid parameters')


class Neural(ct.PublicModel):
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            meta=json.loads(str(f['meta']))
            raw=np.ascontiguousarray(f['params'])
        validate(meta,raw)
        super().__init__(batch.read(ct.PATH))
        self.meta=meta
        self.params=raw
        fit=nb.Fit()
        fit.trees=build.SENTINEL
        fit.size=len(raw)
        fit.weights[0]=len(meta['networks'])
        fit.weights[1:7]=np.asarray(meta['calibration'],float).reshape(-1).tolist()
        for j,d in enumerate(meta['networks']):fit.weights[8+j*4:12+j*4]=d
        fit.nodes=raw.ctypes.data_as(nb.P(nb.Split))
        self.boundary=fit
        self.model.boundary=fit
        # Retain array even if a Python search only holds the Forecast.
        self.model._neural_weights=raw
        self.doc['boundary']={'type':VERSION,'parameters':meta}

    def batch_logit(self,x):
        a=np.ascontiguousarray(x,dtype=np.float64)
        if (a.ndim!=2 or a.shape[1]!=70 or not len(a) or not np.isfinite(a).all() or
            np.abs(a).max()>1000 or np.any(a[:,3]!=1) or np.any(a[:,4:6]) or
            np.any(a[:,52:]) or np.any(a[:,10:27])):
            raise ValueError('noncanonical public boundary rows')
        result=np.empty(len(a),np.float64)
        code=build.library().bs_value_probe(ctypes.byref(self.boundary),a.ctypes.data_as(nb.P(nb.D)),
                                            len(a),result.ctypes.data_as(nb.P(nb.D)))
        if code or not np.isfinite(result).all():raise ValueError('native value failed')
        return result

    def estimate(self,x):
        return ct.logistic(float(self.batch_logit([x])[0]))

    def score(self,group,stage,bank=False):
        s=next(iter(group))[1]
        if s.player_dead or s.hp<=0:return -100.
        if (s.stage_won or s.dealer_hp<=0) and (stage!=3 or bank):return 100.
        x=ct.snapshot(group,1 if bank else stage)
        if x[0] or x[1]:return 200*self.estimate(x)-100
        return 200*ct.logistic(ct.logit(self.doc['open'],x))-100


@lru_cache(maxsize=12)
def load(path,expected):
    path=Path(path)
    if digest(path)!=expected:raise ValueError('changed predictor')
    if path.suffix=='.npz':return Neural(path)
    m=ct.PublicModel(batch.read(path))
    if m.doc['open']!=batch.read(ct.PATH)['open']:raise ValueError('open block changed')
    return m


def predictor(path):
    p=Path(MODELS[path]) if path in MODELS else Path(path)
    return load(p,digest(p))


@contextmanager
def active(m):
    # For experimental runs both old and new predictors execute on the
    # same binary. Its extra code applies only to the tagged neural fit.
    lib=build.library()
    with patch.object(nb,'library',new=lambda:lib),patch.object(ct,'load',new=lambda:m):
        yield m

