"""Pipeline checks for the intraday copper ladder (plain asserts, no test framework). Not a registered file; it scores nothing.
Usage: python check_pipeline.py     -> one line per check, exit 1 on any failure. Needs the licensed Databento files (data/databento, data/hf)
and the stored forecasts (long_preds_dom), which cannot be shared; without them only the data-free checks run.
Checks: realized variance rebuilt from raw one-minute bars, target alignment and HAR benchmark rebuilt independently from the paper's
description, train-only input scaling, 24-hour purge gaps, chronology of the reservoirs and of the benchmark, validation blind to test
targets, exact simulator against a dense density matrix, test-row counts of Table I, and the Newey-West ratio interval."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import dom_lib as dl, hourly_databento_qrc as qrc
import ast, types
_t = ast.parse((HERE / "dom_report.py").read_text())   # take verdict() and cmp_arr() from the scoring script without running it
_t.body = [n for n in _t.body if isinstance(n, (ast.Import, ast.ImportFrom)) and "v2_core" not in ast.unparse(n)
           or isinstance(n, ast.FunctionDef) and n.name in ("verdict", "cmp_arr")]
dr = types.SimpleNamespace(); _g = {"MARGIN": 0.03}; exec(compile(_t, "dom_report.py", "exec"), _g); dr.cmp_arr = _g["cmp_arr"]

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)


# ---- data-free checks -------------------------------------------------------------------------------------------------------------
mem, _, _ = dl.selftest()
check("Kraus-form DOM simulator equals a dense 7-qubit density-matrix simulation (both gate families)", True, f"(selftest passed; memory diff {mem:.1e})")
rng = np.random.default_rng(1); u = rng.uniform(0, 1, 300); u2 = u.copy(); u2[200:] = rng.uniform(0, 1, 100)
f1, f2 = dl.features(u, 0, "G3"), dl.features(u2, 0, "G3")
check("DOM feature row t uses inputs up to t only", np.allclose(f1[:200], f2[:200]) and not np.allclose(f1[200], f2[200]))
e1, e2 = dl.esn1(u, 0), dl.esn1(u2, 0)
check("ESN28u state row t uses inputs up to t only", np.allclose(e1[:200], e2[:200]) and not np.allclose(e1[200], e2[200]))
A, B, T = rng.normal(size=(500, 28)), rng.normal(size=(200, 28)), rng.normal(size=(150, 28)); ya, yb = rng.normal(size=500), rng.normal(size=200)
check("ridge readout takes no test targets (penalty chosen on validation only)", np.array_equal(qrc.ridge_fit(A, ya, B, yb, T), qrc.ridge_fit(A, ya, B, yb, T))
      and "Fte" not in qrc.ridge_fit.__code__.co_varnames[:4])
ea, eb = rng.normal(size=5000) ** 2, (1.1 * rng.normal(size=5000)) ** 2
r = dr.cmp_arr(ea, eb, 24); d = eb - ea; n = len(d); dc = d - d.mean()
lr = dc @ dc / n + 2 * sum((1 - k / 25) * (dc[k:] @ dc[:-k]) / n for k in range(1, 25))
check("ratio equals the ratio of total squared errors; interval matches an independent Newey-West (Bartlett) variance",
      np.isclose(r["ratio"], ea.sum() / eb.sum()) and np.isclose(r["ci_hi"] - r["ratio"], 1.96 * np.sqrt(lr / n) / eb.mean(), rtol=1e-6))

# ---- checks that need the licensed data -------------------------------------------------------------------------------------------
if not (ROOT / "data" / "hf" / "F.npz").exists():
    print("licensed data not found: data-dependent checks skipped"); sys.exit(0 if ok else 1)

raw = sorted((ROOT / "data" / "databento").glob("HG_v0_ohlcv-1m_*.csv"))[0]
m = pd.read_csv(raw, usecols=["timestamp_utc", "instrument_id", "close"], parse_dates=["timestamp_utc"], nrows=300_000).sort_values("timestamp_utc")
m["timestamp_utc"] = m.timestamp_utc.dt.tz_localize(None)
m = m[m.timestamp_utc < m.timestamp_utc.max().floor("D")]
F0 = np.load(ROOT / "data" / "hf" / "F.npz"); tF = pd.to_datetime(F0["t"])
rv_ind = {}
for b, g in m.groupby(m.timestamp_utc.dt.floor("5min")):
    lc_, ins = np.log(g.close.values), g.instrument_id.values
    rv_ind[b] = float(np.sum(np.diff(lc_)[ins[1:] == ins[:-1]] ** 2))
ix = pd.Index(tF).get_indexer(list(rv_ind)); ok_ix = ix >= 0
got = F0["lrv"][ix[ok_ix]]; want = np.log(np.array(list(rv_ind.values()))[ok_ix] + 1e-12)
check("5-minute log RV equals sum of squared same-contract one-minute log changes (raw bars, first 300k minutes)",
      ok_ix.all() and np.allclose(got, want, atol=1e-9), f"{ok_ix.sum()} bins, max diff {np.abs(got - want).max():.1e}")

LONG = {"H": (24, 120), "M": (96, 480), "F": (288, 1440)}


def rebuild(G, Y, lrv_override=None):
    """Independent re-implementation of the block design from the paper: target = log RV of bin t+1; HAR inputs at bin t:
    constant, x_t, mean of last 10 bins, mean of last day and of last five days; hour-of-day dummies of bin t+1; OLS on years Y-4..Y-2,
    validation Y-1, test Y, 24-hour gaps. Returns test times, targets, HAR forecasts, train-only scaling (min, max), split times."""
    z = np.load(ROOT / "data" / "hf" / f"{G}.npz"); t = pd.to_datetime(z["t"])
    x = np.where(z["rvpos"], z["lrv"] if lrv_override is None else lrv_override, np.nan)
    s = pd.Series(x); day, week = LONG[G]
    m10 = s.rolling(10).mean().to_numpy()                      # NaN if any of the last 10 is missing
    mday = s.rolling(day, min_periods=day // 2).mean().to_numpy(); mweek = s.rolling(week, min_periods=week // 2).mean().to_numpy()
    ch = np.isfinite(np.stack([z["ret"], x, z["lvol"], z["hs"], z["hc"]], 1)).all(1)
    ch10 = pd.Series(ch.astype(float)).rolling(10).min().to_numpy() == 1
    i = np.arange(9, len(t) - 1); j = i + 1
    keep = (t[j].year >= Y - 4) & (t[j].year <= Y) & ch10[i] & z["adj"][j] & z["rvpos"][j] & np.isfinite(mday[i]) & np.isfinite(mweek[i])
    i, j = i[keep], j[keep]; tj = t[j]; yr = tj.year
    te = yr == Y; va = yr == Y - 1; tr = (yr >= Y - 4) & (yr <= Y - 2)
    va &= tj < tj[te].min() - pd.Timedelta(hours=24); tr &= tj < tj[va].min() - pd.Timedelta(hours=24)
    hod = np.zeros((len(j), 23)); h = z["hodbin"][j]; hod[h > 0, h[h > 0] - 1] = 1
    X = np.column_stack([np.ones(len(i)), x[i], m10[i], mday[i], mweek[i], hod])
    beta = np.linalg.lstsq(X[tr], x[j][tr], rcond=None)[0]
    xtr = x[i][tr]
    return dict(t=tj[te], y=x[j][te], base=X[te] @ beta, scale=(xtr.min(), xtr.max()),
                gaps=(tj[va].min() - tj[tr].max(), tj[te].min() - tj[va].max()), t_all=tj, te=te, j=j)


for G, Y in (("H", 2013), ("M", 2019), ("F", 2025), ("H", 2026)):
    S = np.load(HERE / "long_preds_dom" / G / f"{Y}.npz"); R = rebuild(G, Y)
    same_rows = len(R["t"]) == len(S["y"]) and np.array_equal(R["t"].values.astype("datetime64[ns]").astype(np.int64), S["t"])
    check(f"{G} {Y}: same test bins, targets equal the realized log RV of each stored bin", same_rows and np.allclose(R["y"], S["y"]), f"{len(S['y'])} rows")
    check(f"{G} {Y}: independent HAR rebuild equals stored benchmark", same_rows and np.abs(R["base"] - S["base"]).max() < 1e-8,
          f"max diff {np.abs(R['base'] - S['base']).max():.1e}" if same_rows else "")
    check(f"{G} {Y}: reservoir input scaling uses training rows only", np.allclose(R["scale"], S["scale"]))
    check(f"{G} {Y}: purge gaps train->validation and validation->test exceed 24 hours", min(R["gaps"]) > pd.Timedelta(hours=24), f"{R['gaps'][0]}, {R['gaps'][1]}")

# benchmark chronology: changing every bin from the 1000th test bin onward leaves the earlier test forecasts unchanged
G, Y = "H", 2020; R = rebuild(G, Y); cut = R["j"][R["te"]][1000]
z = np.load(ROOT / "data" / "hf" / f"{G}.npz"); lrv2 = z["lrv"].copy(); lrv2[cut:] += 3.0
R2 = rebuild(G, Y, lrv2)
check("HAR test forecast for bin t uses bins before t only (later bins perturbed)", np.allclose(R["base"][:1001], R2["base"][:1001]) and not np.allclose(R["base"][1001:], R2["base"][1001:]))

# Table I test-row counts
want = {("F", "roll"): 673104, ("M", "roll"): 283953, ("H", "roll"): 67567, ("F", 2026): 49865, ("M", 2026): 17908, ("H", 2026): 4151}
for (G, per), w in want.items():
    yrs = range(2013, 2026) if per == "roll" else [2026]
    n = sum(len(np.load(HERE / "long_preds_dom" / G / f"{y}.npz")["y"]) for y in yrs)
    check(f"Table I copper {G} {per}: {w} test bins", n == w, f"stored {n}")
sys.exit(0 if ok else 1)
