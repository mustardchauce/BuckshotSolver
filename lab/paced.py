"""Keep CPU-intensive compilation in the background."""
import os
import psutil

def low_priority():
    p = psutil.Process()
    try:
        if os.name == "nt":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        elif p.nice() < 5:
            p.nice(5)
    except (psutil.Error, OSError):
        pass
