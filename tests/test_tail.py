import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tail as T  # noqa: E402

RNG = np.random.default_rng(7)


def test_hill_recovers_pareto_index():
    for a in (1.5, 3.0, 5.0):
        x = (1 - RNG.random(200_000)) ** (-1 / a)  # exact Pareto, x_min = 1
        k = 5000
        est = T.hill(x, k)
        lo, hi = T.hill_ci(est, k)
        assert hi - lo == pytest.approx(2 * 1.959963984540054 * est / math.sqrt(k))
        assert abs(est / a - 1) < 0.04  # standard error is a / sqrt(k), about 1.4%


def test_hill_on_student_t_tracks_degrees_of_freedom():
    x = stats.t.rvs(3, size=400_000, random_state=11)
    assert abs(T.hill(-x, 2000) - 3) < 0.35


def test_gaussian_tail_index_is_large_and_grows_deeper_in_the_tail():
    x = RNG.standard_normal(400_000)
    c = T.hill_curve(-x, 20_000)
    assert c[400] > 5 and c[19_999] > 3.5


def test_hill_curve_matches_definition():
    x = RNG.standard_t(4, 1000)
    s = np.sort(x)[::-1]
    for k in (5, 37, 120):
        h = np.mean(np.log(s[:k])) - np.log(s[k])
        assert abs(T.hill(x, k) - 1 / h) < 1e-12


def test_weissman_is_exact_quantile_for_pareto_in_large_samples():
    a = 3.0
    x = (1 - RNG.random(500_000)) ** (-1 / a)
    for q in (0.999, 0.9999):
        assert abs(T.weissman_var(x, 10_000, q) / (1 - q) ** (-1 / a) - 1) < 0.04


def test_kupiec_known_values():
    lr, p = T.kupiec(1000, 10, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-12) and p == pytest.approx(1.0)
    lr, p = T.kupiec(1000, 25, 0.01)
    expected = -2 * (975 * math.log(0.99) + 25 * math.log(0.01) - 975 * math.log(0.975) - 25 * math.log(0.025))
    assert lr == pytest.approx(expected)
    assert p == pytest.approx(stats.chi2.sf(expected, 1))


def test_christoffersen_detects_clustering():
    clustered = np.zeros(2000, int)
    for s in range(100, 2000, 200):
        clustered[s:s + 5] = 1
    spread = np.zeros(2000, int)
    spread[::40] = 1
    assert T.christoffersen(clustered)[1] < 1e-6
    assert T.christoffersen(spread)[1] > 0.05


def test_traffic_light_zones():
    h = np.zeros(750, int)
    h[:4] = 1; h[250:256] = 1; h[500:512] = 1
    assert T.traffic_light(h) == {"blocks": 3, "green": 1, "yellow": 1, "red": 1}


def test_ewma_recursion():
    r = RNG.standard_normal(100) * 0.01
    s = T.ewma_sigma(r)
    v = np.mean(r[:30] ** 2)
    assert s[30] == pytest.approx(math.sqrt(v))
    v = 0.94 * v + 0.06 * r[30] ** 2
    assert s[31] == pytest.approx(math.sqrt(v))
    assert np.isnan(s[:30]).all()


def test_rolling_var_uses_no_future_data():
    r = RNG.standard_t(4, 1300) * 0.01
    a = T.rolling_var(r)
    r2 = r.copy()
    r2[1150:] *= 5
    b = T.rolling_var(r2)
    j = 1150 - T.WARMUP
    for m in T.METHODS:
        for q in T.LEVELS:
            assert np.array_equal(a["var"][m][q][: j + 1], b["var"][m][q][: j + 1])


def test_historical_var_is_an_order_statistic():
    r = RNG.standard_normal(1100) * 0.01
    R = T.rolling_var(r)
    t = R["t"][0]
    w = np.sort(-r[t - 500:t])[::-1]
    assert R["var"]["historical"][0.99][0] == w[5]
    assert R["var"]["historical"][0.999][0] == w[0]


def test_gaussian_var_fails_on_fat_tails_and_filtered_hill_does_not():
    rng = np.random.default_rng(3)
    v, r = 1e-4, []
    for _ in range(6000):
        x = math.sqrt(v) * rng.standard_t(4) * math.sqrt(0.5)
        r.append(x); v = 2e-6 + 0.08 * x * x + 0.9 * v
    R = T.rolling_var(np.array(r))
    g = T.backtest(R["loss"], R["var"]["gaussian"][0.999], 0.999)
    f = T.backtest(R["loss"], R["var"]["filtered_hill"][0.999], 0.999)
    assert g["ratio"] > 3 and g["p_pof"] < 0.01
    assert 0.3 < f["ratio"] < 2.0
