"""Shared native ranking for planning and execution."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from lab import __version__
from lab.neural import service as base
from . import build
import native_backend as nb
import search
import server

PACKAGE=base.PACKAGE


def ordered(self, rows):
    rows=list(rows)
    n=len(rows)
    if n<2:return rows
    result=(nb.Result*n)(*(nb.Result(v,c,*p) for _,v,c,p in rows))
    order=(nb.I*n)()
    proof=(nb.I*n)(*(self.survival_flag(a) for a,*_ in rows))
    clear=int(self.clear_after_win or self.bank_on_win)
    if build.library().bs_fast_order(result,n,clear,proof,order):
        raise RuntimeError('Failed to order candidate moves')
    return [rows[i] for i in order]


@contextmanager
def active(filename=PACKAGE):
    kernel=build.identity()
    lib=build.library()
    with base.active(filename) as meta:
        digest=sha256((meta['model_fingerprint']+kernel['sha256']).encode()+Path(__file__).read_bytes())
        info=dict(meta,model_fingerprint=digest.hexdigest()[:16],native_build=kernel['source_id'],
                  selection_rule='shared-ranking',version=__version__)
        with patch.object(nb,'library',lambda:lib),patch.object(search.Solver,'ordered_rows',ordered), \
             patch.multiple(server,MODEL_FINGERPRINT=info['model_fingerprint'],NATIVE_BUILD=info['native_build'],
                            status=lambda pid=None:dict(base.BASE_STATUS(pid),**info)):
            yield info
