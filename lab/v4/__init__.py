"""Public-only learned value experiments, isolated from the production solver."""
from pathlib import Path
import os
from .. import ROOT

LAB=ROOT/'runtime'/'lab'
BASE=LAB/'v4'
HERE=Path(__file__).resolve().parent
MODELS={'v1':ROOT/'solver/models/public_v1.json','v2':LAB/'fitDev/candidate.json',
        'v3':LAB/'score_study/model/candidate.json'}


def limit_threads():
    for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.environ['PYTHONHASHSEED']='0'


limit_threads()

