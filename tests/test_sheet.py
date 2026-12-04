import json

import pytest

from basket import sheet


def test_helpers_are_json_safe():
    assert sheet._num(float("nan")) is None
    assert sheet._num(1.23456, 2) == 1.23
    import pandas as pd
    s = pd.Series(range(500), dtype=float)
    assert len(sheet._spark(s)) == sheet.SPARK_POINTS
    assert sheet._compact(["2024-01-02T00:00:00"]) == ["2024-01-02"]


def test_thinned_charts_keep_the_full_compounding():
    import numpy as np
    import pandas as pd
    from basket import charts
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=2600)
    r = pd.DataFrame({"a": np.random.default_rng(0).normal(0.0005, 0.01, 2600)}, index=idx)
    cum = (1 + r["a"]).cumprod()
    growth = sheet._thin_lines(charts.cumulative(r, "g")).data[0]
    dd = sheet._thin_lines(charts.drawdowns(r, "d"), keep_lows=True).data[0]
    assert len(growth.y) <= sheet.MAX_POINTS
    assert growth.y[-1] == pytest.approx(cum.iloc[-1])
    assert min(dd.y) == pytest.approx((cum / cum.cummax() - 1).min())


@pytest.mark.slow
def test_build_sheet_offline_has_the_contract():
    out = sheet.build_sheet(offline=True)
    json.dumps(out, allow_nan=False)  # no NaN leaks
    for key in ("project", "as_of", "headline", "tiles", "sections", "ideas", "charts", "caveats"):
        assert key in out
    assert out["tiles"] and all({"label", "value", "spark"} <= set(t) for t in out["tiles"])
    assert out["ideas"] and [i["rank"] for i in out["ideas"]] == list(range(1, len(out["ideas"]) + 1))
    for i in out["ideas"]:
        assert {"expected", "worst", "n"} <= set(i["stats"])
