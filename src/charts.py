"""Charts (PNG and interactive HTML in outputs/) and the dashboard (dashboard.html).

    python src/charts.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

import tail as T
from data import returns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
M = json.load(open(OUT / "metrics.json"))
IX = M["indices"]
INK, MUTED, GRID = "#1F2430", "#5B6475", "#E3E7EE"
GAUSS, HILL, HIST = "#D9822B", "#00798C", "#7A4FA0"
MCOL = {"gaussian": "#D9822B", "ewma_gaussian": "#E8B04B", "historical": "#7A4FA0", "hill": "#5FA8D3", "filtered_hill": "#00798C"}
SPX = "^GSPC" if "^GSPC" in IX else list(IX)[0]
HF = str(M["meta"]["headline_frac"])


def style(fig, title, h=560, w=1100):
    fig.update_layout(title=dict(text=title, x=0.02, font=dict(size=19, color=INK)), height=h, width=w,
                      paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=70, r=30, t=85, b=60),
                      font=dict(family="Calibri, Arial", color=MUTED, size=12), legend=dict(orientation="h", y=-0.14, x=0.02))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#C9CED8")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#9AA3B2")
    return fig


def save(fig, name):
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    fig.write_image(OUT / f"{name}.png", scale=2)


def order():
    return sorted(IX, key=lambda t: IX[t]["hill_left"][HF]["alpha"])


def tail_index_bars():
    ts = order()
    names = [IX[t]["name"] for t in ts]
    a = [IX[t]["hill_left"][HF]["alpha"] for t in ts]
    lo = [IX[t]["hill_left"][HF]["ci"][0] for t in ts]
    hi = [IX[t]["hill_left"][HF]["ci"][1] for t in ts]
    ar = [IX[t]["hill_right"]["alpha"] for t in ts]
    nu = [IX[t]["student_t_nu"] for t in ts]
    fig = go.Figure()
    fig.add_vrect(x0=0, x1=4, fillcolor="#B3412E", opacity=0.06, line_width=0)
    fig.add_trace(go.Scatter(x=a, y=names, mode="markers", name="Hill alpha, losses (95% interval)",
                             error_x=dict(type="data", symmetric=False, array=np.subtract(hi, a), arrayminus=np.subtract(a, lo), color=HILL, thickness=1.5),
                             marker=dict(color=HILL, size=11, line=dict(color="white", width=1.5))))
    fig.add_trace(go.Scatter(x=ar, y=names, mode="markers", name="Hill alpha, gains", marker=dict(color=MUTED, size=8, symbol="diamond-open")))
    fig.add_trace(go.Scatter(x=nu, y=names, mode="markers", name="Student-t degrees of freedom (MLE)", marker=dict(color=GAUSS, size=8, symbol="x")))
    fig.add_vline(x=4, line=dict(color="#B3412E", dash="dot"), annotation_text="alpha < 4: kurtosis is infinite", annotation_position="top left")
    fig.add_vline(x=2, line=dict(color="#B3412E", dash="dash"), annotation_text="alpha < 2: variance is infinite", annotation_position="bottom right")
    fig.update_xaxes(title_text="Tail index alpha (a Gaussian has alpha = infinity; lower means fatter)", range=[1.5, 4.6])
    style(fig, f"Every index has a fat left tail: Hill tail index on the worst {float(HF)*100:.1f}% of days over 20 years", h=720)
    save(fig, "01_tail_index_by_index")


def hill_plots():
    ts = order()
    n = len(ts)
    cols = 6
    rows = math.ceil(n / cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[IX[t]["name"] for t in ts], vertical_spacing=0.09, horizontal_spacing=0.035)
    for i, t in enumerate(ts):
        c = np.array(IX[t]["hill_curve"])
        k = np.arange(1, len(c) + 1)
        se = c / np.sqrt(k)
        r, cc = i // cols + 1, i % cols + 1
        fig.add_trace(go.Scatter(x=k, y=c + 1.96 * se, line=dict(width=0), showlegend=False, hoverinfo="skip"), r, cc)
        fig.add_trace(go.Scatter(x=k, y=c - 1.96 * se, fill="tonexty", fillcolor="rgba(0,121,140,0.15)", line=dict(width=0), showlegend=False, hoverinfo="skip"), r, cc)
        fig.add_trace(go.Scatter(x=k, y=c, line=dict(color=HILL, width=2), name="Hill alpha(k)", showlegend=i == 0), r, cc)
        kh = IX[t]["hill_left"][HF]["k"]
        fig.add_trace(go.Scatter(x=[kh], y=[c[kh - 1]], mode="markers", marker=dict(color=INK, size=7), name="Headline k (2.5%)", showlegend=i == 0), r, cc)
        fig.update_yaxes(range=[0, 8], row=r, col=cc)
    fig.update_annotations(font_size=12)
    style(fig, "Hill plots: tail index against the number of tail observations k, with 95% bands (a flat stretch is the estimate)", h=230 * rows + 140, w=1500)
    save(fig, "02_hill_plots")


def loglog_tail():
    d = returns()[SPX]
    L = np.sort(-d["r"])[::-1]
    n = len(L)
    m = int(0.10 * n)
    x = L[:m]
    p = np.arange(1, m + 1) / n
    mu, sd = d["r"].mean(), d["r"].std(ddof=1)
    xs = np.geomspace(x[-1], x[0] * 1.3, 120)
    k = IX[SPX]["hill_left"][HF]["k"]
    a = IX[SPX]["hill_left"][HF]["alpha"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x * 100, y=p, mode="markers", name="Observed: share of days with a loss at least this large", marker=dict(color=INK, size=5)))
    fig.add_trace(go.Scatter(x=xs * 100, y=norm.sf((xs + mu) / sd), name="Gaussian with the same mean and volatility", line=dict(color=GAUSS, width=3, dash="dash")))
    fig.add_trace(go.Scatter(x=xs * 100, y=(k / n) * (xs / L[k]) ** (-a), name=f"Power law from Hill (alpha = {a:.2f})", line=dict(color=HILL, width=3)))
    for q, lab in ((0.99, "1 in 100 days"), (0.999, "1 in 1,000 days")):
        fig.add_hline(y=1 - q, line=dict(color=GRID, width=1), annotation_text=lab, annotation_position="bottom left")
    fig.update_xaxes(type="log", title_text="Daily loss (%, log scale)")
    fig.update_yaxes(type="log", title_text="Probability of a loss at least this large (log scale)", range=[math.log10(0.5 / n), math.log10(0.12)])
    worst = IX[SPX]["worst_day"]
    style(fig, f"{IX[SPX]['name']}: on log-log axes the real tail is a straight line, the Gaussian falls off a cliff "
               f"(worst day {worst['return']*100:.1f}% on {worst['date']})", h=620)
    save(fig, "03_loglog_tail_sp500")


def violation_heatmap():
    ts = order()
    lv = M["meta"]["levels"]
    meth = M["meta"]["methods"]
    fig = make_subplots(rows=1, cols=len(lv), subplot_titles=[f"VaR {q*100:g}%" for q in lv], horizontal_spacing=0.02, shared_yaxes=True)
    for j, q in enumerate(lv):
        z = [[IX[t]["backtest"][m][str(q)]["ratio"] for m in meth] for t in ts]
        txt = [[f"{IX[t]['backtest'][m][str(q)]['violations']}" for m in meth] for t in ts]
        fig.add_trace(go.Heatmap(z=np.log2(np.maximum(np.array(z), 1 / 16)), x=["Gauss", "EWMA", "Hist", "Hill", "F-Hill"], y=[IX[t]["name"] for t in ts],
                                 zmin=-3, zmax=3, zmid=0, colorscale=[[0, "#2A6FDB"], [0.5, "#F7F7F7"], [1, "#B3412E"]],
                                 text=txt, texttemplate="%{text}", textfont=dict(size=9), showscale=j == len(lv) - 1,
                                 customdata=z, hovertemplate="%{y}<br>%{x}<br>violations %{text}<br>actual / expected %{customdata:.2f}<extra></extra>",
                                 colorbar=dict(title="actual / expected", tickvals=[-3, -2, -1, 0, 1, 2, 3], ticktext=["1/8", "1/4", "1/2", "1", "2", "4", "8"])), 1, j + 1)
    fig.update_yaxes(autorange="reversed")
    style(fig, "VaR violations by index and model (numbers are counts; red means more breaches than the confidence level allows)", h=720, w=1500)
    save(fig, "04_violation_heatmap")


def aggregate_bars():
    lv = M["meta"]["levels"]
    fig = go.Figure()
    for m in M["meta"]["methods"]:
        a = [M["aggregate"][m][str(q)] for q in lv]
        fig.add_trace(go.Bar(x=[f"{q*100:g}%" for q in lv], y=[x["ratio"] for x in a], name=M["meta"]["method_names"][m], marker_color=MCOL[m],
                             text=[f"{x['ratio']:.2f}" for x in a], textposition="outside",
                             customdata=[[x["violations"], x["expected"]] for x in a],
                             hovertemplate="%{x}<br>%{customdata[0]} violations vs %{customdata[1]:.0f} expected<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=INK, dash="dot"), annotation_text="exactly as promised")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Violations / expected, all indices pooled", type="log", tickvals=[0.5, 1, 2, 4, 8], ticktext=["0.5", "1", "2", "4", "8"])
    fig.update_xaxes(title_text="VaR confidence level")
    style(fig, "The further into the tail, the worse the Gaussian gets: 9 times too many breaches at 99.9%, while the Hill models stay near or below 1", h=600)
    save(fig, "05_violations_by_level")


def var_timeline():
    S = M["spx_series"]
    dates, loss = S["dates"], np.array(S["loss"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=loss * 100, name="Daily loss (gains shown below zero)", mode="lines", line=dict(color="#9AA3B2", width=0.8)))
    for m, lab in (("gaussian", "Gaussian 99.9% VaR"), ("filtered_hill", "Filtered Hill 99.9% VaR")):
        v = np.array(S[f"{m}_999"])
        fig.add_trace(go.Scatter(x=dates, y=v * 100, name=lab, line=dict(color=MCOL[m], width=1.8)))
        hit = loss > v
        fig.add_trace(go.Scatter(x=np.array(dates)[hit], y=loss[hit] * 100, mode="markers", name=f"Breach of {lab} ({int(hit.sum())})",
                                 marker=dict(color=MCOL[m], size=9, symbol="x" if m == "gaussian" else "circle-open", line=dict(width=2))))
    fig.update_yaxes(title_text="Loss (%)", range=[-6, 14])
    style(fig, f"{IX[SPX]['name']}: a 1-in-1,000-day Gaussian VaR is breached far more often than once in four years", h=600, w=1300)
    save(fig, "06_var_timeline_sp500")


def surface():
    s = M["surfaces"][SPX]
    z = np.array(s["alpha"]).T
    fig = go.Figure(go.Surface(x=s["dates"], y=[f * 100 for f in s["fracs"]], z=z, cmin=1.5, cmax=6,
                               colorscale=[[0, "#8E2C1F"], [0.35, "#E39B7B"], [0.7, "#BFD9DD"], [1, "#00798C"]],
                               colorbar=dict(title="alpha", len=0.7),
                               hovertemplate="window ending %{x}<br>tail %{y:.1f}% of days<br>alpha %{z:.2f}<extra></extra>"))
    fig.update_layout(scene=dict(xaxis_title="Window end (4-year rolling)", yaxis_title="Tail fraction k/n (%)", zaxis_title="Hill alpha",
                                 camera=dict(eye=dict(x=-1.6, y=-1.6, z=0.75))))
    style(fig, f"{IX[SPX]['name']}: rolling 4-year Hill tail index across thresholds; it never gets near Gaussian territory", h=720)
    save(fig, "07_hill_surface_3d_sp500")


def sigma_events():
    P = M["summary"]["pooled_sigma_events"]
    ks = list(P)
    obs = [P[k]["observed"] for k in ks]
    exp = [P[k]["gaussian_expected"] for k in ks]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"{k} sigma" for k in ks], y=obs, name="Observed days", marker_color=INK, text=obs, textposition="outside"))
    fig.add_trace(go.Bar(x=[f"{k} sigma" for k in ks], y=exp, name="Expected if returns were Gaussian", marker_color=GAUSS,
                         text=[f"{e:.2g}" for e in exp], textposition="outside"))
    fig.update_yaxes(type="log", title_text="Number of days (log scale)")
    fig.update_xaxes(title_text="Daily loss beyond k standard deviations, all indices pooled")
    style(fig, f"Days the Gaussian calls impossible happen every year: {M['summary']['total_days']:,} index-days pooled", h=560)
    save(fig, "08_sigma_events")


def dashboard():
    data = returns()
    meta = {t: {"name": IX[t]["name"], "region": IX[t]["region"], "alpha": IX[t]["hill_left"][HF], "alpha_right": IX[t]["hill_right"],
                "kurt": IX[t]["excess_kurtosis"], "vol": IX[t]["vol_annual"], "worst": IX[t]["worst_day"], "nu": IX[t]["student_t_nu"],
                "start": IX[t]["start"], "end": IX[t]["end"]} for t in IX}
    S0 = M["surfaces"][SPX]
    cfg = {"meta": M["meta"], "indices": meta, "order": order(),
           "surf": {k: S0[k] for k in ("window", "step", "fracs", "ks")},
           "data": {t: {"d0": data[t]["dates"], "r": [float(x) for x in data[t]["r"]]} for t in IX}}
    html = (ROOT / "src" / "dashboard_template.html").read_text().replace("/*CFG*/{}", json.dumps(cfg, separators=(",", ":")))
    (ROOT / "dashboard.html").write_text(html)


if __name__ == "__main__":
    tail_index_bars()
    hill_plots()
    loglog_tail()
    violation_heatmap()
    aggregate_bars()
    var_timeline()
    surface()
    sigma_events()
    dashboard()
