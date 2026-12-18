"""Compile a side-by-side kernel, preserving the release sources and fingerprints."""
from . import ROOT, HERE,BASE
from .. import batch
from ..paced import low_priority
import native_build
import native_backend as nb
from unittest.mock import patch
import argparse
import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
import shutil
import sys
from functools import lru_cache
from uuid import uuid4

SENTINEL=-4107
TEST=r"""
API int bs_value_build() {return bs::NEURAL_MARKER;}
API int bs_value_probe(const Fit *fit, const double *x, int n, double *out) {
    if (!fit || !out || !x || n<1 || n>1000000) return BAD_INPUT;
    return guarded([&]{
        Features f;
        for (int i=0;i<n;++i) {
            std::copy_n(x+i*FEATURES,FEATURES,f.x);
            out[i]=f.logit(*fit);
        }
    });
}
"""


def generated():
    src={p.name:p.read_bytes() for p in native_build.SOURCES}
    src['neural.hpp']=(HERE/'neural.hpp').read_bytes()
    s=src['forecast.hpp'].decode('utf8')
    before='double logit(const Fit &fit) const {'
    dep='#include "graph.hpp"'
    if s.count(before)!=1 or s.count(dep)!=1:raise RuntimeError('unexpected forecast implementation')
    src['forecast.hpp']=s.replace(dep,dep+'\n#include "neural.hpp"').replace(
        before,before+'\n        if(fit.trees==NEURAL_MARKER) return net_logit(fit,x);').encode('utf8')
    src['kernel.cpp']+=TEST.encode('utf8')
    return src


def files(materialize=False):
    data=generated()
    ident=hashlib.sha256(b''.join(data[k] for k in sorted(data))+Path(__file__).read_bytes()).hexdigest()[:16]
    dest=BASE/'native'/ident
    folder=dest/'src'
    if materialize:folder.mkdir(parents=True,exist_ok=True)
    src=tuple(folder/k for k in sorted(data))
    for p in src:
        if not p.exists() and materialize:p.write_bytes(data[p.name])
        if not p.exists() or p.read_bytes()!=data[p.name]:raise RuntimeError('build with python -m lab.neural.build first')
    return dest,src


def isolated(materialize=False):
    dest,src=files(materialize)
    return patch.multiple(native_build,BUILD=dest,SOURCES=src)


def compile_kernel():
    low_priority()
    with isolated(True):
        target=native_build.target()
        if native_build.verify(target):return target
        temp=target.with_name('tmp_'+uuid4().hex+target.suffix)
        compiler=shutil.which('g++') or shutil.which('clang++')
        if not compiler:raise RuntimeError('C++17 compiler needed')
        flags=['-std=c++17','-O3','-ffp-contract=off','-DNDEBUG','-Wall','-Wextra','-shared']
        flags+=['-static'] if os.name=='nt' else ['-fPIC','-fvisibility=hidden','-pthread']
        subprocess.run([compiler,*flags,'src/kernel.cpp','-o',temp.name],cwd=target.parent,check=True)
        os.replace(temp,target)
        batch.write(target.with_suffix('.json'),dict(source_id=native_build.source_id(),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),flags=flags,
            compiler=subprocess.check_output([compiler,'--version'],errors='replace').splitlines()[0]))
        if not native_build.verify(target):raise RuntimeError('digest mismatch')
        return target


def identity():
    with isolated():
        path=native_build.target()
        if not native_build.verify(path):raise RuntimeError('stale neural kernel. Run python -m lab.neural.build')
        return batch.read(path.with_suffix('.json'))


@lru_cache(maxsize=1)
def library():
    with isolated():
        lib=nb.library.__wrapped__()
    lib.bs_value_build.argtypes=[]
    lib.bs_value_build.restype=nb.I
    if lib.bs_value_build()!=SENTINEL:raise RuntimeError('wrong neural backend')
    lib.bs_value_probe.argtypes=[nb.P(nb.Fit),nb.P(nb.D),nb.I,nb.P(nb.D)]
    lib.bs_value_probe.restype=nb.I
    return lib


if __name__=='__main__':
    print('Kernel',compile_kernel(),flush=True)
    print(identity(),library().bs_value_build(),flush=True)

