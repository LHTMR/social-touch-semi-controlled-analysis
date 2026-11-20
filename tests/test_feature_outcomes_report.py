"""Page text checks, page payload and collected tables of the feature-outcome chain (no model fitting)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.feature_outcomes import collect as CO
from analysis.feature_outcomes import report_page as RP
from analysis.feature_outcomes import verify as V

UNITS = ["ST13-01 tap", "ST13-01 stroke"]
FORBIDDEN = ("tier ", "fix__", "footseed")
GOOD = "<html><body><script>var x='tier A fix__ ST13-01 tap ST13-01 stroke';</script><p>Each single touch is taken as is. ST13-01 tap and ST13-01 stroke.</p></body></html>"


def test_a_clean_page_passes():
    RP.check_page_text(GOOD, FORBIDDEN, UNITS)


@pytest.mark.parametrize("bad,match", [
    ("<p>the tier B fits</p>", "internal labels"),
    ("<p>fix__mean_core</p>", "internal labels"),
    ("<p>every touch counts</p>", "bare 'touch'"),
    ("<p>__PLOTLY__</p>", "placeholder"),
])
def test_visible_text_problems_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        RP.check_page_text(GOOD.replace("</body>", bad + "</body>"), FORBIDDEN, UNITS)


def test_script_style_and_code_text_is_not_visible_text():
    page = "<style>.tier {}</style><script>touch tier </script><code>fix__x touch</code><p>single touch ok ST13-01 tap</p>"
    RP.check_page_text(page, FORBIDDEN, ["ST13-01 tap"])


def test_a_missing_unit_raises():
    with pytest.raises(ValueError, match="missing on the page"):
        RP.check_page_text(GOOD, FORBIDDEN, UNITS + ["ST99-99 tap"])


def test_template_has_every_placeholder_and_no_internal_label_in_its_visible_text():
    text = RP.TEMPLATE.read_text(encoding="utf-8")
    for ph in ("__TITLE__", "__PLOTLY__", "__HEAD__", "__PAYLOAD__"):
        assert text.count(ph) == 1, ph
    vis = RP.visible_text(text)
    assert "tier" not in vis.lower()


def test_check_counts_and_raises_on_the_first_failure():
    chk = V.Check()
    chk(True, "fine")
    with pytest.raises(ValueError, match="verify failed: boom"):
        chk(False, "boom")
    assert chk.n == 2


def test_p_value_exists_only_for_a_complete_chance_test(tmp_path):
    from analysis.equation_search import settings
    from analysis.equation_search.config import load_config
    from pathlib import Path
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "equation_search.yaml")
    settings.activate(cfg)
    n = cfg.chance_test.n_shuffles
    fits = [{"unit": "ST13-01 tap", "outcome_name": "core area", "tier": "B", "n_used": 30, "phase": 2, "grid_points_skipped": 0,
             "curves": {"single": [], "pairs": []},
             "final": {"equation": "e", "cv_r2": 0.2, "cv_r2_nested": 0.1, "terms": [["flat", []]] * 3, "pair": None},
             "nested": {"r2_linear": 0.0, "r2_gp_log": 0.1, "r2_gp_raw": None}, "linear": {"cv_r2": 0.0}, "gp": {"cv_r2": 0.1},
             "interaction_chosen": "none"}]
    done = pd.DataFrame([{"unit": "ST13-01 tap", "outcome": "core area", "n_shuffles_done": n, "null_p95": 0.05, "perm_p": 1 / (n + 1), "perm_pass": True}])
    part = pd.DataFrame([{"unit": "ST13-01 tap", "outcome": "core area", "n_shuffles_done": 1, "null_p95": np.nan, "perm_p": np.nan, "perm_pass": np.nan}])
    fits[0]["outcome"] = "area_core_mm2"   # page_fits keys use the outcome column, the perm table the outcome name
    full = CO.page_fits(fits, done, n)["ST13-01 tap||area_core_mm2"]
    partial = CO.page_fits(fits, part, n)["ST13-01 tap||area_core_mm2"]
    assert full["perm_pass"] is True and full["perm_p"] == pytest.approx(1 / (n + 1))
    assert partial["perm_pass"] is None and partial["perm_p"] is None and partial["null_p95"] is None
