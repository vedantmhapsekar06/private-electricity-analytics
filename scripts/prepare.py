import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent.parent))
from ppel import data
data.OUT.mkdir(parents=True, exist_ok=True)
which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("home1", "all"): data.prepare_home1()
if which in ("homes", "all"): data.prepare_homes()
