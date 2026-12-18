"""BuckshotSolver public inference modules."""
from pathlib import Path
import sys
__version__ = "1.0"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'solver'))
