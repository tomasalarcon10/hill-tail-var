"""Run the study and write outputs/metrics.json (the single source for README numbers).

    python src/report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

import tail as T
from data import returns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
HEADLINE_FRAC = 0.025
FRACS = [0.01, 0.025, 0.05]
SPX = "^GSPC"


def describe(r, dates) -> dict:
    L = -r
    n = len(r)
    jb = stats.jarque_bera(r)
    i_min, i_max = int(np.argmin(r)), int(np.argmax(r))
    d = {"n": n, "start": dates[0], "end": dates[-1], "years": n / 252,
         "mean_annual": float(r.mean() * 252), "vol_annual": float(r.std(ddof=1) * np.sqrt(252)),
         "skew": float(stats.skew(r)), "excess_kurtosis": float(stats.kurtosis(r)),
         "jarque_bera": float(jb.statistic), "worst_day": {"date": dates[i_min], "return": float(r[i_min])},
         "best_day": {"date": dates[i_max], "return": float(r[i_max])}}
    left = {}
    for f in FRACS:
        k = int(round(f * n))
        a = T.hill(L, k)
        lo, hi = T.hill_ci(a, k)
        left[str(f)] = {"k": k, "alpha": a, "ci": [lo, hi]}
    d["hill_left"] = left
    k = int(round(HEADLINE_FRAC * n))
    a_r = T.hill(r, k)
    d["hill_right"] = {"k": k, "alpha": a_r, "ci": list(T.hill_ci(a_r, k))}
    nu, loc, sc = stats.t.fit(r)
    d["student_t_nu"] = float(nu)
    d["hill_curve"] = [float(x) for x in T.hill_curve(L, int(0.10 * n))]
    d["sigma_events"] = T.sigma_events(r)
    # full-sample quantiles against the Gaussian with the same mean and volatility
    mu, sd = r.mean(), r.std(ddof=1)
    q_rows = []
    for q in T.LEVELS:
        emp = float(np.quantile(L, q))
        g = float(-mu + T.Z[q] * sd)
        w = T.weissman_var(L, k, q) if n * (1 - q) < k else emp
        q_rows.append({"level": q, "empirical": emp, "gaussian": g, "hill": w, "ratio_empirical_to_gaussian": emp / g,
                       "gaussian_exceed_rate": float(np.mean(L > g)), "expected_rate": 1 - q})
    d["quantiles"] = q_rows
    return d


def backtests(r) -> tuple[dict, dict]:
    R = T.rolling_var(r)
    res = {}
    for m in T.METHODS:
        res[m] = {}
        for q in T.LEVELS:
            b = T.backtest(R["loss"], R["var"][m][q], q)
            if q == 0.99:
                b["traffic_light"] = T.traffic_light((R["loss"] > R["var"][m][q]).astype(int))
            res[m][str(q)] = b
    return res, R


def aggregate(per: dict) -> dict:
    agg = {}
    for m in T.METHODS:
        agg[m] = {}
        for q in T.LEVELS:
            rows = [per[t]["backtest"][m][str(q)] for t in per]
            x = sum(b["violations"] for b in rows)
            e = sum(b["expected"] for b in rows)
            a = {"violations": x, "expected": e, "ratio": x / e,
                 "reject_pof": sum(b["p_pof"] < 0.05 for b in rows),
                 "reject_cc": sum(b["p_cc"] < 0.05 for b in rows),
                 "too_many": sum(b["p_pof"] < 0.05 and b["violations"] > b["expected"] for b in rows),
                 "n_indices": len(rows)}
            if q == 0.99:
                tl = [b["traffic_light"] for b in rows]
                a["traffic_light"] = {k: sum(t[k] for t in tl) for k in ("blocks", "green", "yellow", "red")}
            agg[m][str(q)] = a
    return agg


def main():
    OUT.mkdir(exist_ok=True)
    data = returns()
    per, surfaces, spx_series = {}, {}, None
    for t, d in data.items():
        r = d["r"]
        desc = describe(r, d["dates"])
        bt, R = backtests(r)
        per[t] = {"name": d["name"], "region": d["region"], **desc, "backtest": bt,
                  "eval_start": d["dates"][T.WARMUP], "eval_days": len(R["t"])}
        surfaces[t] = T.rolling_hill_surface(-r, d["dates"])
        if t == SPX:
            spx_series = {"dates": [d["dates"][i] for i in R["t"]], "loss": R["loss"].tolist(),
                          **{f"{m}_99": R["var"][m][0.99].tolist() for m in T.METHODS},
                          **{f"{m}_999": R["var"][m][0.999].tolist() for m in T.METHODS}}
        print(f"{t:10s} n={len(r)} alpha={desc['hill_left'][str(HEADLINE_FRAC)]['alpha']:.2f} "
              f"kurt={desc['excess_kurtosis']:.1f} g99={bt['gaussian']['0.99']['ratio']:.2f} fh99={bt['filtered_hill']['0.99']['ratio']:.2f} "
              f"g999={bt['gaussian']['0.999']['ratio']:.2f} fh999={bt['filtered_hill']['0.999']['ratio']:.2f}")
    agg = aggregate(per)
    alphas = [per[t]["hill_left"][str(HEADLINE_FRAC)]["alpha"] for t in per]
    pooled_sig = {}
    for k in (3, 4, 5, 6, 7):
        obs = sum(e["observed"] for t in per for e in per[t]["sigma_events"] if e["k"] == k)
        exp = sum(e["gaussian_expected"] for t in per for e in per[t]["sigma_events"] if e["k"] == k)
        pooled_sig[str(k)] = {"observed": obs, "gaussian_expected": exp}
    metrics = {
        "meta": {"levels": T.LEVELS, "z": {str(q): T.Z[q] for q in T.LEVELS}, "methods": T.METHODS, "method_names": T.METHOD_NAMES,
                 "gauss_window": T.GAUSS_WINDOW, "hist_window": T.HIST_WINDOW, "evt_window": T.EVT_WINDOW, "evt_k": T.EVT_K,
                 "ewma_lambda": T.EWMA_LAMBDA, "warmup": T.WARMUP, "headline_frac": HEADLINE_FRAC, "fracs": FRACS,
                 "n_indices": len(per), "tickers": list(per)},
        "summary": {"alpha_median": float(np.median(alphas)), "alpha_min": float(min(alphas)), "alpha_max": float(max(alphas)),
                    "alpha_min_index": list(per)[int(np.argmin(alphas))], "alpha_max_index": list(per)[int(np.argmax(alphas))],
                    "n_alpha_below_4": int(sum(a < 4 for a in alphas)),
                    "n_ci_below_4": int(sum(per[t]["hill_left"][str(HEADLINE_FRAC)]["ci"][1] < 4 for t in per)),
                    "total_days": int(sum(per[t]["n"] for t in per)),
                    "total_eval_days": int(sum(per[t]["eval_days"] for t in per)),
                    "pooled_sigma_events": pooled_sig},
        "aggregate": agg,
        "indices": per,
        "surfaces": surfaces,
        "spx_series": spx_series,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, default=float))
    return metrics


if __name__ == "__main__":
    m = main()
    for q in T.LEVELS:
        print(q, {mm: (m["aggregate"][mm][str(q)]["violations"], round(m["aggregate"][mm][str(q)]["expected"], 1),
                       round(m["aggregate"][mm][str(q)]["ratio"], 2), m["aggregate"][mm][str(q)]["reject_pof"]) for mm in T.METHODS})
    print({mm: m["aggregate"][mm]["0.99"]["traffic_light"] for mm in T.METHODS})
    print(m["summary"])
