"""Lets `python -m pytest` from the repo root find the veq package in veq/src. Without this, the repo-root folder veq/ is
imported as an empty namespace package and every test sees `module 'veq' has no attribute 'score'`."""
import sys
from pathlib import Path

_src = str(Path(__file__).resolve().parent / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
_mod = sys.modules.get("veq")
if _mod is not None and getattr(_mod, "__file__", None) is None:
    del sys.modules["veq"]
