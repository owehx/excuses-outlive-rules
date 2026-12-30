"""Reruns a study's fixed analysis without its rounding to two decimals, so that tables and figures round only once.
The analysis files are not changed: the run folder is copied, their `round` is replaced, and the output is results_exact.json.
    uv run --no-project --with numpy --with pandas python cloud/exact.py cloud/mirror/analyze.py runs/study2/m1
"""
import builtins
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path


def main(script: Path, run: Path) -> None:
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location("analysis", script)
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    for m in (a, sys.modules.get("analyze")):  # report.py takes its bootstrap from analyze.py
        if m:
            m.round = lambda v, n=0: builtins.round(v, 6)
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / run.name
        shutil.copytree(run, d)
        judge = hasattr(a, "judge")
        (a.judge if judge else a.main)(d)
        name = "judge.json" if judge else "results.json"
        shutil.copy(d / name, run / name.replace(".json", "_exact.json"))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
