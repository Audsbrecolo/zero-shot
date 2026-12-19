import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import detect
from functools import partial
detect.HttpModel = partial(detect.HttpModel, timeout=2400)
raise SystemExit(detect.main())
