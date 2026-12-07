// The dashboard's JavaScript must reproduce src/tail.py for every index: Hill curve, all backtests and the rolling surface.
const {chromium} = require("playwright"); const fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, ".."); const M = JSON.parse(fs.readFileSync(path.join(root, "outputs/metrics.json")));
(async () => {
  let html = fs.readFileSync(path.join(root, "dashboard.html"), "utf8");
  if (fs.existsSync("/tmp/plotly.min.js")) html = html.replace(/<script src="https:\/\/cdn\.plot\.ly[^"]+"><\/script>/, () => "<script>" + fs.readFileSync("/tmp/plotly.min.js", "utf8") + "</script>");
  const tmp = path.join(require("os").tmpdir(), "htv_dash.html"); fs.writeFileSync(tmp, html);
  const b = await chromium.launch({executablePath: process.env.BP}); const p = await b.newPage({viewport: {width: 1500, height: 1000}});
  const errs = []; p.on("pageerror", e => errs.push(String(e))); await p.goto("file://" + tmp); await p.waitForTimeout(500);
  const R = await p.evaluate(() => { const out = {};
    for (const t of Object.keys(CFG.data)) { const d = CFG.data[t], L = d.r.map(x => -x), api = window.__api, Rv = api.rollingVar(d.r), bt = {};
      for (const m of CFG.meta.methods) { bt[m] = {}; for (const q of CFG.meta.levels) bt[m][q] = api.backtest(Rv.loss, Rv.var[m][q], q); }
      out[t] = {hc: api.hillCurve(L, Math.floor(0.10 * d.r.length)), bt, S: api.surface(L, d.d0, CFG.surf)}; }
    return out; });
  let n = 0, bad = 0, worst = 0;
  const eq = (js, py, w, tol = 1e-9) => { n++; const g = Math.abs(js - py) / Math.max(1, Math.abs(py)); if (Number.isFinite(g)) worst = Math.max(worst, g);
    if (!(g < tol)) { bad++; if (bad < 20) console.log("MISMATCH", w, js, py); } };
  for (const t of M.meta.tickers) { const P = M.indices[t], J = R[t];
    eq(J.hc.length, P.hill_curve.length, `${t} hill length`); P.hill_curve.forEach((a, i) => eq(J.hc[i], a, `${t} hill k=${i + 1}`));
    for (const m of M.meta.methods) for (const q of M.meta.levels) { const pb = P.backtest[m][String(q)], jb = J.bt[m][q];
      for (const f of ["violations", "lr_pof", "p_pof", "lr_ind", "p_ind", "p_cc"]) eq(jb[f], pb[f], `${t} ${m} ${q} ${f}`, f === "violations" ? 0.5 : 1e-7);
      if (q === 0.99) for (const z of ["green", "yellow", "red"]) eq(jb.traffic_light[z], pb.traffic_light[z], `${t} ${m} tl ${z}`, 0.5); }
    const PS = M.surfaces[t]; eq(J.S.alpha.length, PS.alpha.length, `${t} surface rows`);
    PS.alpha.forEach((row, i) => row.forEach((a, j) => eq(J.S.alpha[i][j], a, `${t} surface ${i},${j}`))); }
  await p.screenshot({path: path.join(root, "outputs/dashboard_screenshot.png"), fullPage: true});
  if (errs.length) { bad += errs.length; console.log(errs); }
  console.log(`dashboard: checked ${n} values on ${M.meta.tickers.length} indices, mismatches ${bad}, worst relative gap ${worst.toExponential(1)}`); await b.close(); process.exit(bad ? 1 : 0);
})();
