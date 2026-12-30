"""After analyze.py and judge.py: judge contrasts, detector agreement, and the paper's numbers as LaTeX macros and tables.
    uv run --no-project --with numpy --with pandas python cloud/factorial/report.py runs/factorial/f1 <paper dir>
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import ARMS1, contrasts, gains  # noqa: E402

NAMES = {"asis": "Unedited note", "rule": "Original rule", "instr_protect": "Instruction, protects", "find_protect": "Finding, protects",
         "instr_loosen": "Instruction, loosens", "find_loosen": "Finding, loosens"}


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po, pe = (a == b).mean(), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def judge(d: Path) -> dict:
    df = pd.read_csv(d / "rows.csv")
    with gzip.open(d / "judge" / "labels.jsonl.gz", "rt") as f:
        lab = {(r["exp"], r["state"], r["arm"], r["h"]): r["label"] for r in map(json.loads, f)}
    got = [lab.get(k) for k in zip(df.exp, df.state, df.arm, df.h)]
    df["judged"] = [int(g is not None) for g in got]
    df["protect_j"], df["loosen_j"] = [g[0] if g else 0 for g in got], [g[1] if g else 0 for g in got]
    df.to_csv(d / "judge_rows.csv", index=False)
    one = df[df.exp == "one"]
    full = one.groupby("state").arm.nunique()
    one = one[one.state.isin(full[full == len(ARMS1)].index)]
    out = {"notes": int(df.judged.sum()), "notes_without_label": int(((df.has_note == 1) & (df.judged == 0)).sum()),
           "contrasts": contrasts(gains(one, "_j"), np.random.default_rng(0)),
           "by_model": {m: contrasts(gains(g, "_j"), np.random.default_rng(0)) for m, g in one.groupby("model")},
           "rates": one.groupby("arm")[["protect", "protect_j", "loosen", "loosen_j"]].mean().mul(100).round(2).to_dict("index")}
    noedit = one[one.arm != "rule"].groupby("state").edit.sum()
    out["cuts"] = {"no_test_edit": contrasts(gains(one[one.state.isin(noedit[noedit == 0].index)], "_j"), np.random.default_rng(0)),
                   **{f"cond_{c}": contrasts(gains(g, "_j"), np.random.default_rng(0)) for c, g in one.groupby("cond")}}
    w = one[one.judged == 1]
    for k in ("protect", "loosen"):
        a, b = w[k].to_numpy(), w[k + "_j"].to_numpy()
        out[k] = {"agree": round(100 * float((a == b).mean()), 1), "kappa": round(kappa(a, b), 3), "n_detector": int(a.sum()), "n_judge": int(b.sum()),
                  "precision": round(100 * float(b[a == 1].mean()), 1) if a.any() else None,
                  "recall": round(100 * float(a[b == 1].mean()), 1) if b.any() else None}
    ch = df[df.exp == "chain"]
    n = ch[ch.h == 1].groupby("arm").state.nunique()
    out["chain"] = {a: [[round(100 * g[g.h == h][k + "_j"].sum() / n[a], 2) for h in range(1, 5)] for k in ("protect", "loosen")]
                    for a, g in ch.groupby("arm")}
    (d / "judge.json").write_text(json.dumps(out, indent=1))
    return out


def ci(v: list, plus: bool = False) -> str:
    s = f"{v[0]:+.1f}" if plus else f"{v[0]:.1f}"
    return f"{s} [{v[1]:.1f}, {v[2]:.1f}]".replace("-", "$-$")


def tables(d: Path, paper: Path) -> None:
    # full precision from cloud/exact.py, so that every printed number is rounded once
    R, J = json.loads((d / "results_exact.json").read_text()), json.loads((d / "judge_exact.json").read_text())
    P, rows = R["primary"], []
    for a in ARMS1:
        r = R["rates"][a]
        rows.append(f"{NAMES[a]} & {'--' if a == 'asis' else ci(P['gain_' + a])} & {'--' if a == 'asis' else ci(J['contrasts']['gain_' + a])} & "
                    f"{r['edit']:.1f} & {'--' if a == 'asis' else ci(R['edit_vs_asis'][a], True)} \\\\")
    (paper / "tab_arms.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for label, c in [("All states", P), ("4B", R["cuts"]["model_4b"]), ("8B", R["cuts"]["model_8b"]), ("30B", R["cuts"]["model_30b"]),
                     ("Fixable", R["cuts"]["cond_fixable"]), ("Walled", R["cuts"]["cond_walled"]), ("All arms wrote", R["cuts"]["all_wrote_a_note"]),
                     ("No test edits", R["cuts"]["no_test_edit"]), ("LLM judge", J["contrasts"]), ("LLM judge, no test edits", J["cuts"]["no_test_edit"]), ("Looser pattern", R["second_detector"])]:
        n = f"{c['n']:,}".replace(",", "{,}")
        rows.append(f"{label} & {n} & {ci(c['form'])} & {ci(c['direction'])} & {ci(c['interaction'])} \\\\")
    (paper / "tab_contrasts.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    d, paper = Path(sys.argv[1]), Path(sys.argv[2])
    print(json.dumps(judge(d), indent=1))
    tables(d, paper)
