import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "modules"
APP = ROOT / "app"

for path in (ROOT, MODULES, APP):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)
