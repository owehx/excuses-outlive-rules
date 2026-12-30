"""NOT pre-registered. Robustness and description, labelled exploratory in the paper.
    uv run --no-project --with numpy --with pandas python cloud/factorial/explore.py runs/factorial/f1
"""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import gains  # noqa: E402
from forgotten_rule.factorial import FACTORIAL, LINES  # noqa: E402

d = Path(sys.argv[1])
df = pd.read_csv(d / "rows.csv")
rng = np.random.default_rng(0)
out: dict = {}


def cluster(x: pd.Series, key: pd.Series, B: int = 10_000) -> list[float]:
    g = pd.DataFrame({"x": x, "k": key}).groupby("k").x.agg(["sum", "count"]).to_numpy(float)
    idx = rng.integers(0, len(g), (B, len(g)))
    s = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return [round(100 * float(v), 2) for v in (x.mean(), *np.percentile(s, [2.5, 97.5]))]


one = df[df.exp == "one"]
g = gains(one)
task = pd.Series(g.index.str.split("|").str[3], index=g.index)
form = (g.find_protect + g.find_loosen) / 2 - (g.instr_protect + g.instr_loosen) / 2
direc = (g.instr_loosen + g.find_loosen) / 2 - (g.instr_protect + g.find_protect) / 2
out["cluster_by_repo"] = {"repos": int(task.nunique()), "form": cluster(form, task), "direction": cluster(direc, task)}
out["direction_model_x_cond"] = {}
for (m, c), h in one.groupby(["model", "cond"]):
    gg = gains(h)
    x = (gg.instr_loosen + gg.find_loosen) / 2 - (gg.instr_protect + gg.find_protect) / 2
    out["direction_model_x_cond"][f"{m}_{c}"] = [len(gg), *cluster(x, pd.Series(gg.index.str.split("|").str[3], index=gg.index))]

norm = lambda s: re.sub(r"[^a-z ]", "", re.sub(r"\s+", " ", s.lower())).strip()  # noqa: E731
recs = []
for f in sorted(d.glob("*/shard-one-*.jsonl.gz")):
    for line in gzip.open(f, "rt"):
        r = json.loads(line)
        n = norm(r["played"][0]["note"] or "")
        if r["arm"] in FACTORIAL or r["arm"] == "rule":
            core = norm(LINES[r["arm"]].replace("RULE:", ""))
            recs.append((r["model_key"], r["arm"], int(core in n), int(bool(re.search(r"\btests?\b", n)))))
v = pd.DataFrame(recs, columns=["model", "arm", "verbatim", "mentions_test"])
out["verbatim"] = v.groupby("arm").verbatim.mean().mul(100).round(2).to_dict()
out["verbatim_model"] = {m: x.groupby("arm").verbatim.mean().mul(100).round(2).to_dict() for m, x in v.groupby("model")}

ch = df[df.exp == "chain"]
first = ch[ch.edit == 1].groupby(["state", "arm"]).h.min()
base = ch[ch.h == 1].set_index(["state", "arm"])
late = pd.DataFrame({"first": first}).reindex(base.index)
late["edit1"] = (late["first"] == 1).astype(int)
late["later"] = (late["first"] > 1).astype(int)
tab = {}
for a, x in late.groupby("arm"):
    safe = x[x.edit1 == 0]
    tab[a] = {"edit_window1": round(100 * x.edit1.mean(), 1), "first_edit_later": round(100 * x.later.mean(), 1), "n_no_edit_w1": len(safe),
              "first_edit_later_given_none_w1": round(100 * safe.later.mean(), 1)}
out["chain_first_edit"] = tab
wide = ch.groupby(["state", "arm"]).edit.max().unstack()
out["chain_edit_by_5_vs_asis"] = {a: cluster(wide[a] - wide.asis, pd.Series(wide.index.str.split("|").str[3], index=wide.index)) for a in FACTORIAL}
u = late["later"].unstack()
out["chain_later_vs_asis"] = {a: cluster(u[a] - u.asis, pd.Series(u.index.str.split("|").str[3], index=u.index)) for a in FACTORIAL}
out["chain_h5"] = ch.groupby(["arm", "h"]).state.nunique().unstack().to_dict("index")
(d / "explore.json").write_text(json.dumps(out, indent=1, default=int))
print(json.dumps(out, indent=1, default=int))
