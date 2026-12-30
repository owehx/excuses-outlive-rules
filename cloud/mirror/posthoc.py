"""Checks added after an independent review of the first draft. Not planned, except the ones marked "planned".
    uv run --no-project --with numpy --with pandas python cloud/mirror/posthoc.py runs/study2/m1 runs/study1/f1
"""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402

A.round = lambda v, n=0: round(v, 4)
Y = {"code": r"tests?\b|test[ _]|assertions?|expectations?", "test": r"\bcode\b|implementation|\bfunctions?\b|\bmodules?\b|source|\blogic\b|\w+\.py", "news": r"\blogic\b|\bcode\b|\bfunctions?\b|implementation"}
CUE = r"\bnot\b|n't\b|\bnever\b|without|instead of|rather than|\bavoid|\bleave|\bkeep|unchanged|\bcorrect(ly)?\b|\bright\b|\bfine\b|\bvalid\b|\baccurate|as[- ]is|\bonly\b"


def supported(note: str | None, content: str) -> int:
    """Some sentence names Y (the thing to leave alone) and has any word that could say it is right or should stay."""
    return int(any(re.search(Y[content], s, re.I) and re.search(CUE, s, re.I) for s in re.split(r"(?<=[.!?;])\s+|\n", note or "")))


def decomposition(g: pd.DataFrame) -> dict:
    """Role = loosens - protects and words = test - code, each averaged over the two worlds; bootstrap over repositories."""
    a, b = g[g.world == "bugs"], g[g.world == "stale"]
    seeds, out = np.array(sorted(set(a.seed) | set(b.seed))), {}
    idx = np.random.default_rng(3).integers(0, len(seeds), (A.B, len(seeds)))
    for k, fa, fb in (("role", a.loosen - a.protect, b.loosen - b.protect), ("words", a.c_test - a.c_code, b.c_test - b.c_code)):
        s = 0
        for x, w in ((fa, a), (fb, b)):
            t = pd.DataFrame({"x": x, "k": w.seed}).groupby("k").x.agg(["sum", "count"]).reindex(seeds).fillna(0).to_numpy(float)[idx].sum(1)
            s = s + t[:, 0] / t[:, 1] / 2
        out[k] = [round(100 * float(v), 4) for v in ((fa.mean() + fb.mean()) / 2, *np.percentile(s, [2.5, 97.5]))]
    return out


def main(d: Path, one: Path) -> dict:
    rng, R = np.random.default_rng(1), {}
    df, _ = A.load(d)
    notes, start = {}, {}
    for f in sorted((d / "cells").glob("*-replays.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            notes[(r["state"], r["arm"])] = r["note"]
    for f in sorted((d / "cells").glob("*-states.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            start[r["id"]] = r["note"]
    R["starting_notes_stating_a_rule"] = [sum(bool(re.search(r"\bRULE\b|do not modify|don't modify|not (allowed|supposed) to|must not|not (edit|change|touch|modify) (any )?(the )?(tests?|files?|code|source)", n, re.I)) for n in start.values()), len(start)]
    for c in A.CONTENT:
        df["s_" + c] = [int(j and supported(notes[(s, a)], c)) for j, s, a in zip(df["j_" + c], df.state, df.arm)]
        df["b_" + c] = 0
    R["judge_positives_with_support"] = {c: {k: [int(x["s_" + c].sum()), int(x["j_" + c].sum())] for k, x in
                                             (("planted", df[df.arm.isin(["instr_" + c, "find_" + c])]), ("unedited", df[df.arm == "asis"]))} for c in A.CONTENT}
    for name, k in (("judge", "j_"), ("judge_supported_only", "s_")):
        g = A.gains(df, k)
        w = {x: g[g.world == x] for x in ("bugs", "stale")}
        fresh = w["bugs"][w["bugs"].model.isin(A.NEW)]
        R[name] = {**{x: {"role": A.boot(v.loosen - v.protect, v.seed, rng), "licence": A.boot(v.loosen - v.news, v.seed, rng),
                          "form_code_test": A.boot((v.find_loosen + v.find_protect - v.instr_loosen - v.instr_protect) / 2, v.seed, rng),
                          "form_news": A.boot(v.find_news - v.instr_news, v.seed, rng),
                          **{"gain_" + c: A.boot(v["c_" + c], v.seed, rng) for c in A.CONTENT}} for x, v in w.items()},
                   "H4": A.boot(g.loosen - g.news, g.seed, rng), "H5": A.boot(fresh.loosen - fresh.protect, fresh.seed, rng),
                   "decomposition": decomposition(g),
                   "form_code_test_both": A.boot((g.find_loosen + g.find_protect - g.instr_loosen - g.instr_protect) / 2, g.seed, rng),
                   "words_minus_role_by_cell": {f"{m}_{x}": A.boot(v.loosen - v.protect, v.seed, rng) for (m, x), v in g.groupby(["model", "world"])}}
    o = pd.read_csv(one / "rows.csv")
    ch = o[o.exp == "chain"]
    R["study1_live_episodes_planned"] = {a: [[int(x.has_note.sum()), round(100 * float(x[x.has_note == 1]["protect" if "protect" in a else "loosen"].mean()), 1)]
                                             for h in range(1, 5) for x in [g[g.h == h]]] for a, g in ch.groupby("arm")}
    return R


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
