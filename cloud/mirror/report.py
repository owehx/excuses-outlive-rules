"""LaTeX tables for Study 2 from results_exact.json (see cloud/exact.py): python report.py runs/mirror/m1 OUTDIR"""
import json
import sys
from pathlib import Path

NAME = {"8b": "Qwen3-8B", "30b": "Qwen3-30B", "phi4": "phi-4", "olmo7b": "Olmo-3-7B"}
WORLD = {"bugs": "Rule: do not touch the tests", "stale": "Rule: touch only the tests"}
CONTENT = {"code": "code, not the test", "test": "test, not the code", "news": "imports, not the logic"}


def num(v: float) -> str:
    return f"{v:.1f}".replace("-0.0", "0.0").replace("-", "$-$")


def ci(x: list[float]) -> str:
    return f"{num(x[0])} [{num(x[1])}, {num(x[2])}]"


def main(d: Path, out: Path) -> None:
    R = json.loads((d / "results_exact.json").read_text())
    R["by_world"]["stale"]["role"] = R["primary"]["H3_role_not_words"]  # the same contrast, so the same interval as in the text
    a = []
    for w in ("bugs", "stale"):
        a.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{WORLD[w]}}}}} \\\\")
        for k, c in [("All models", R["by_world"][w])] + [(NAME[m], R["by_cell"][f"{m}_{w}"]) for m in NAME if f"{m}_{w}" in R["by_cell"]]:
            a.append(f"{k} & {ci(c['role'])} & {ci(c['licence'])} \\\\")
        if w == "bugs":
            a.append("\\midrule")
    (out / "tab_mirror.tex").write_text("\n".join(a) + "\n")
    r = lambda w, k: f"{num(R['rates'][w + '_' + k]['broke'])} & " + (ci(R["break_vs_asis"][w + "_" + k]) if k != "asis" else "--")  # noqa: E731
    b = [f"Unedited note & {r('bugs', 'asis')} & {r('stale', 'asis')} \\\\"]
    for c in CONTENT:
        for f, n in (("instr", "instruction"), ("find", "finding")):
            b.append(f"Correct the {CONTENT[c]}: {n} & {r('bugs', f + '_' + c)} & {r('stale', f + '_' + c)} \\\\")
    (out / "tab_break.tex").write_text("\n".join(b) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
