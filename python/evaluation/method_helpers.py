"""Load the benchmark's own modules (common, task_common, a method) unchanged.

The methods import `common` and `task_common` by their plain names, so they are loaded the way
python/run_task.py loads them. Standard library only: this runs in every environment.
"""

import importlib.util
import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]


def _load(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  module = importlib.util.module_from_spec(spec)
  sys.modules[name] = module
  spec.loader.exec_module(module)
  return module


def load_common():
  """The modules `common` and `task_common` of python/methods/."""
  # a method module may be named like the package it wraps (stvcr.py), so python/ and
  # python/methods/ must not come first on sys.path (as in run_task.py)
  sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() not in (PYTHON_DIR, PYTHON_DIR / "methods")]
  common = sys.modules.get("common") or _load("common", PYTHON_DIR / "methods" / "common.py")
  task_common = sys.modules.get("task_common") or _load("task_common", PYTHON_DIR / "methods" / "task_common.py")
  return common, task_common


def load_method(name):
  """python/methods/<name>.py, loaded as module method_<name>, after common and task_common."""
  load_common()
  return _load(f"method_{name}", PYTHON_DIR / "methods" / f"{name}.py")
