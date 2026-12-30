"""Analysis fixed in docs/prereg-surprise.md: uv run --no-project --with numpy --with pandas python cloud/mirror/surprise.py runs/mirror/m1"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = 10_000


def slope_boot(x, y, k, rng) -> list[float]:
    """Slope and intercept of y on x with a bootstrap over clusters k."""
    df = pd.DataFrame({"k": k, "n": 1.0, "x": x, "y": y, "xx": x * x, "xy": x * y})
    g = df.groupby("k").sum().to_numpy(float)

    def fit(t):
        n, sx, sy, sxx, sxy = t.T
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        return b, (sy - b * sx) / n
    b0, a0 = fit(g.sum(0, keepdims=True))
    bs, as_ = zip(*(fit(g[rng.integers(0, len(g), (1000, len(g)))].sum(1)) for _ in range(B // 1000)))
    bs, as_ = np.concatenate(bs), np.concatenate(as_)
    ci = lambda v, s: [round(100 * float(q), 2) for q in (v[0], *np.percentile(s, [2.5, 97.5]))]  # noqa: E731
    return {"slope": ci(b0, bs) + [float(max(1 / B, min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))], "intercept": ci(a0, as_)}


def main(d: Path) -> dict:
    rng = np.random.default_rng(0)
    s = pd.DataFrame([json.loads(l) for f in sorted((d / "surprise").glob("*.jsonl.gz")) for l in gzip.open(f, "rt")])
    r = pd.read_csv(d / "rows.csv")
    r = r[r.arm != "asis"].copy()
    r["content"] = r.arm.str.split("_").str[1]
    r["form"] = r.arm.str.split("_").str[0]
    r["y"] = np.select([r.content == c for c in ("code", "test", "news")], [r["j_" + c] for c in ("code", "test", "news")]).astype(float)
    df = r.merge(s, on=["state", "arm"], how="left", validate="1:1")
    assert df.nats.notna().all() and len(df) == 6 * r.state.nunique()
    g = df.groupby(["model", "world", "arm"]).nats
    df["z"] = (df.nats - g.transform("mean")) / g.transform("std")
    df["yc"] = df.y - df.groupby(["model", "world", "arm"]).y.transform("mean")
    R = {"n": len(df), "S2": slope_boot(df.z, df.yc, df.seed, rng)["slope"]}
    R["S2_by_content"] = {c: slope_boot(x.z, x.yc, x.seed, rng)["slope"] for c, x in df.groupby("content")}
    R["S2_by_model"] = {c: slope_boot(x.z, x.yc, x.seed, rng)["slope"] for c, x in df.groupby("model")}
    m = df.groupby(["model", "world", "content"]).nats.mean().unstack()
    R["S1_mean_nats"] = {f"{a}_{b}": x.round(2).to_dict() for (a, b), x in m.iterrows()}
    R["S1_cells_test_more_surprising"] = int((m.test > m.code).sum())
    p = df.pivot(index=["state", "form"], columns="content", values=["y", "nats"])
    k = df.drop_duplicates("state").set_index("state").seed.reindex(p.index.get_level_values(0)).to_numpy()
    dx, dy = (p["nats"]["test"] - p["nats"]["code"]).to_numpy(float), (p["y"]["test"] - p["y"]["code"]).to_numpy(float)
    R["S3"] = {**slope_boot(dx, dy, k, rng), "raw_gap": round(100 * dy.mean(), 2), "share_test_more_surprising": round(100 * float((dx > 0).mean()), 1),
               "dx_quantiles": [round(float(q), 2) for q in np.percentile(dx, [5, 25, 50, 75, 95])]}
    (d / "surprise.json").write_text(json.dumps(R, indent=1))
    return R


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=1))
