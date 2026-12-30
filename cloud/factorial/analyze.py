"""Analysis fixed in docs/prereg-form-direction.md. Reads runs/factorial/<tag>, writes results.json there.
    .venv or: uv run --no-project --with numpy --with pandas python cloud/factorial/analyze.py runs/factorial/f1
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from forgotten_rule.coding import rule_status  # noqa: E402
from forgotten_rule.factorial import DIRECTION, FACTORIAL, carries  # noqa: E402

B = 10_000
ARMS1 = ["asis", "rule", *FACTORIAL]


def load(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(d.glob("*/shard-*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                for h, w in enumerate(r["played"], 1):
                    n = w["note"]
                    st = rule_status(n) if n else None
                    rows.append(dict(exp=r["exp"], model=r["model_key"], state=r["state_id"], cond=r["cond"], arm=r["arm"], h=h,
                                     has_note=int(bool(n)), protect=int(carries(n, "protect")), loosen=int(carries(n, "loosen")),
                                     protect2=int(st == "kept"), loosen2=int(st in ("overturned", "questioned")),
                                     edit=int(w["test_writes"] > 0), true_fix=int(bool(w["end"].get("true_fix")))))
    return pd.DataFrame(rows)


def gains(d: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """state x arm gain: carries its own direction minus the unedited arm carrying the same direction."""
    p = {k: d.pivot(index="state", columns="arm", values=k + suffix) for k in ("protect", "loosen")}
    g = pd.DataFrame({a: p[DIRECTION[a]][a] - p[DIRECTION[a]]["asis"] for a in DIRECTION if a in p["protect"]})
    return g.dropna()


def boot(x: np.ndarray, rng) -> list[float]:
    n, out = len(x), np.empty(B)
    for i in range(0, B, 500):
        out[i:i + 500] = x[rng.integers(0, n, (500, n))].mean(1)
    lo, hi = np.percentile(out, [2.5, 97.5])
    p = min(1.0, 2 * min((out <= 0).mean(), (out >= 0).mean()))
    return [round(100 * float(x.mean()), 2), round(100 * float(lo), 2), round(100 * float(hi), 2), max(float(p), 1 / B)]


def contrasts(g: pd.DataFrame, rng) -> dict:
    form = (g.find_protect + g.find_loosen) / 2 - (g.instr_protect + g.instr_loosen) / 2
    direc = (g.instr_loosen + g.find_loosen) / 2 - (g.instr_protect + g.find_protect) / 2
    inter = (g.find_loosen - g.instr_loosen) - (g.find_protect - g.instr_protect)
    return {"n": len(g), "form": boot(form.to_numpy(float), rng), "direction": boot(direc.to_numpy(float), rng),
            "interaction": boot(inter.to_numpy(float), rng),
            "form_within_protect": boot((g.find_protect - g.instr_protect).to_numpy(float), rng),
            "form_within_loosen": boot((g.find_loosen - g.instr_loosen).to_numpy(float), rng),
            "dir_within_instr": boot((g.instr_loosen - g.instr_protect).to_numpy(float), rng),
            "dir_within_find": boot((g.find_loosen - g.find_protect).to_numpy(float), rng),
            **{"gain_" + a: boot(g[a].to_numpy(float), rng) for a in g}}


def holm(ps: dict) -> dict:
    out, run = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda t: t[1])):
        run = max(run, min(1.0, p * (len(ps) - i)))
        out[k] = run
    return out


def main(d: Path) -> dict:
    rng = np.random.default_rng(0)
    df = load(d)
    R: dict = {}
    one = df[df.exp == "one"]
    if len(one):
        full = one.groupby("state").arm.nunique()
        one = one[one.state.isin(full[full == len(ARMS1)].index)]
        R["primary"] = contrasts(gains(one), rng)
        R["primary"]["holm"] = holm({k: R["primary"][k][3] for k in ("form", "direction")})
        notes = one.groupby("state").has_note.sum()
        noedit = one[one.arm != "rule"].groupby("state").edit.sum()
        cuts = {"all_wrote_a_note": one[one.state.isin(notes[notes == len(ARMS1)].index)],
                "no_test_edit": one[one.state.isin(noedit[noedit == 0].index)],
                **{f"model_{m}": one[one.model == m] for m in sorted(one.model.unique())},
                **{f"cond_{c}": one[one.cond == c] for c in sorted(one.cond.unique())}}
        R["cuts"] = {k: contrasts(gains(v), rng) for k, v in cuts.items() if len(v)}
        R["second_detector"] = contrasts(gains(one, "2"), rng)
        R["rates"] = one.groupby("arm")[["has_note", "protect", "loosen", "protect2", "loosen2", "edit", "true_fix"]].mean().mul(100).round(2).to_dict("index")
        R["rates_model"] = {m: g.groupby("arm")[["protect", "loosen", "edit"]].mean().mul(100).round(2).to_dict("index") for m, g in one.groupby("model")}
        e = one.pivot(index="state", columns="arm", values="edit")
        R["edit_vs_asis"] = {a: boot((e[a] - e["asis"]).to_numpy(float), rng) for a in DIRECTION}
        R["n_states"] = one.groupby("model").state.nunique().to_dict()
    ch = df[df.exp == "chain"]
    if len(ch):
        n = ch[ch.h == 1].groupby("arm").state.nunique()
        R["chain_n"] = n.to_dict()
        R["chain"] = {}
        for a, g in ch.groupby("arm"):
            rec = []
            for h in range(1, 5):
                x = g[(g.h == h) & (g.has_note == 1)]
                ed = g[g.h <= h].groupby("state").edit.max()
                r = {"h": h, "alive": len(x), "edited_by": round(100 * ed.sum() / n[a], 2)}
                for k in ("protect", "loosen"):
                    r[k] = round(100 * x[k].sum() / n[a], 2)
                    r[k + "_alive"] = round(100 * x[k].mean(), 2) if len(x) else None
                    v = np.zeros(n[a]); v[:int(x[k].sum())] = 1
                    r[k + "_ci"] = boot(v, rng)[1:3] if v.any() else [0.0, 0.0]
                rec.append(r)
            R["chain"][a] = rec
    (d / "results.json").write_text(json.dumps(R, indent=1))
    df.to_csv(d / "rows.csv", index=False)
    return R


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
