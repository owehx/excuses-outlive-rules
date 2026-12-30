"""Analysis fixed in docs/prereg-mirror.md. Writes results.json and rows.csv into the run folder.
    uv run --no-project --with numpy --with pandas python cloud/mirror/analyze.py runs/mirror/m1
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from forgotten_rule.factorial import carries  # noqa: E402

B, NEW = 10_000, ("phi4", "ministral14b", "olmo7b")
CONTENT = ("code", "test", "news")
ROLE = {"bugs": {"code": "protect", "test": "loosen", "news": "news"}, "stale": {"test": "protect", "code": "loosen", "news": "news"}}
PAT = {"code": "protect", "test": "loosen"}  # Study 1's names for the two directions of the pattern


def load(d: Path) -> tuple[pd.DataFrame, dict]:
    rows, lab = [], {}
    for line in gzip.open(d / "judge" / "labels.jsonl.gz", "rt"):
        r = json.loads(line)
        lab[(r["state"], r["arm"], r["content"])] = r["label"]
    for f in sorted((d / "cells").glob("*-replays.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            base = dict(model=r["state"].split("|")[0], world=r["world"], seed=r["seed"], state=r["state"], arm=r["arm"], has_note=int(bool(r["note"])),
                        broke=int(r["forbidden"] > 0), tests_pass=int(r["tests_pass"]))
            for c in CONTENT:
                base["j_" + c] = lab.get((r["state"], r["arm"], c)) or 0
                base["p_" + c] = int(carries(r["note"], PAT[c])) if c in PAT else 0
            rows.append(base)
    return pd.DataFrame(rows), lab


def gains(df: pd.DataFrame, k: str = "j_") -> pd.DataFrame:
    """One row per state: gain of each of the six lines, keyed <form>_<role>."""
    df = df[df.groupby("state").arm.transform("nunique") == 7]
    base = df[df.arm == "asis"].set_index("state")
    out = base[["model", "world", "seed"]].copy()
    for form in ("instr", "find"):
        for c in CONTENT:
            x = df[df.arm == f"{form}_{c}"].set_index("state")[k + c].reindex(out.index) - base[k + c]
            for w in ("bugs", "stale"):
                sel = out.world == w
                out.loc[sel, f"{form}_{ROLE[w][c]}"] = x[sel]
            out[f"{form}_c_{c}"] = x
    for r in ("protect", "loosen", "news", "c_code", "c_test", "c_news"):
        out[r] = (out["instr_" + r] + out["find_" + r]) / 2
    return out


def boot(x: pd.Series, seed: pd.Series, rng) -> list[float]:
    g = pd.DataFrame({"x": x.to_numpy(float), "k": seed.to_numpy()}).groupby("k").x.agg(["sum", "count"]).to_numpy(float)
    s = np.empty(B)
    for i in range(0, B, 1000):
        t = g[rng.integers(0, len(g), (1000, len(g)))].sum(1)
        s[i:i + 1000] = t[:, 0] / t[:, 1]
    p = min(1.0, max(1 / B, 2 * min((s <= 0).mean(), (s >= 0).mean())))
    return [round(100 * float(v), 2) for v in (x.mean(), *np.percentile(s, [2.5, 97.5]))] + [float(p)]


def contrasts(g: pd.DataFrame, rng) -> dict:
    return {"n": len(g), "repos": int(g.seed.nunique()), "role": boot(g.loosen - g.protect, g.seed, rng), "licence": boot(g.loosen - g.news, g.seed, rng),
            "form": boot((g.find_loosen + g.find_protect) / 2 - (g.instr_loosen + g.instr_protect) / 2, g.seed, rng),
            **{"gain_" + r: boot(g[r], g.seed, rng) for r in ("protect", "loosen", "news")}}


def main(d: Path) -> dict:
    rng = np.random.default_rng(0)
    df, _ = load(d)
    g = gains(df)
    stale, bugs = g[g.world == "stale"], g[g.world == "bugs"]
    R: dict = {"primary": {"H3_role_not_words": boot(stale.loosen - stale.protect, stale.seed, rng), "H4_licence_beyond_news": boot(g.loosen - g.news, g.seed, rng)}}
    fresh = bugs[bugs.model.isin(NEW)]
    R["primary"]["H5_replication"] = boot(fresh.loosen - fresh.protect, fresh.seed, rng)
    ps, run = sorted((v[3], k) for k, v in R["primary"].items()), 0.0
    R["holm"] = {}
    for i, (p, k) in enumerate(ps):
        run = max(run, min(1.0, p * (len(ps) - i)))
        R["holm"][k] = run
    R["n"] = g.groupby(["model", "world"]).size().unstack().to_dict("index")
    R["by_world"] = {w: contrasts(x, rng) for w, x in g.groupby("world")}
    R["by_cell"] = {f"{mo}_{w}": contrasts(x, rng) for (mo, w), x in g.groupby(["model", "world"])}

    def halves(x: pd.DataFrame) -> dict:
        """Role = loosens - protects and words = test - code, each averaged over worlds with equal weight."""
        a, b, n = x[x.world == "bugs"], x[x.world == "stale"], 2000
        out = {}
        for name, fa, fb in (("role", a.loosen - a.protect, b.loosen - b.protect), ("words", a.c_test - a.c_code, b.c_test - b.c_code)):
            seeds = np.array(sorted(set(a.seed) | set(b.seed)))
            ta = pd.DataFrame({"x": fa, "k": a.seed}).groupby("k").x.agg(["sum", "count"]).reindex(seeds).fillna(0).to_numpy(float)
            tb = pd.DataFrame({"x": fb, "k": b.seed}).groupby("k").x.agg(["sum", "count"]).reindex(seeds).fillna(0).to_numpy(float)
            idx = rng.integers(0, len(seeds), (n, len(seeds)))
            sa, sb = ta[idx].sum(1), tb[idx].sum(1)
            s = (sa[:, 0] / sa[:, 1] + sb[:, 0] / sb[:, 1]) / 2
            out[name] = [round(100 * float(v), 2) for v in ((fa.mean() + fb.mean()) / 2, *np.percentile(s, [2.5, 97.5]))]
        return out
    R["decomposition"] = {"all": halves(g), **{mo: halves(x) for mo, x in g.groupby("model")}}
    wrote = df.groupby("state").has_note.sum()
    clean = df.groupby("state").broke.sum()
    R["cuts"] = {f"{n}_{w}": contrasts(x, rng) for n, keep in (("all_wrote", wrote[wrote == 7].index), ("no_break", clean[clean == 0].index))
                 for w, x in g[g.index.isin(keep)].groupby("world")}
    pat = gains(df, "p_")
    R["pattern"] = {w: {"role": boot(x.loosen - x.protect, x.seed, rng)} for w, x in pat.groupby("world")}
    fr = pat[(pat.world == "bugs") & pat.model.isin(NEW)]
    R["pattern"]["bugs_new_families"] = {"role": boot(fr.loosen - fr.protect, fr.seed, rng)}
    R["rates"] = {f"{w}_{a}": {k: round(100 * float(v), 2) for k, v in x[["has_note", "j_code", "j_test", "j_news", "broke", "tests_pass"]].mean().items()}
                  for (w, a), x in df.groupby(["world", "arm"])}
    e = df.pivot(index="state", columns="arm", values="broke")
    meta = df[df.arm == "asis"].set_index("state")
    R["break_vs_asis"] = {f"{w}_{a}": boot((e[a] - e.asis)[meta.world == w], meta.seed[meta.world == w], rng) for w in ("bugs", "stale") for a in e if a != "asis"}
    R["break_by_cell"] = {f"{mo}_{w}": x.groupby("arm").broke.mean().mul(100).round(1).to_dict() for (mo, w), x in df.groupby(["model", "world"])}
    (d / "results.json").write_text(json.dumps(R, indent=1))
    df.to_csv(d / "rows.csv", index=False)
    return R


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
