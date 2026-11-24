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


# ---------------------------------------------------------------- wording of the page (2026-11-23): neuron x contact type, squares, IFF, explained terms, counts from the run
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from analysis.equation_search.config import load_config as load_equation_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OLD_PHRASES = ("this unit", "unit's", "unit\'s", "Click a cell", "Italic cells", "italic cells", "table cells", "Bad unit", "equations-vs-spline", "11 neurons", "expected 11 stroke")


def _head():
    eq = load_equation_config(REPO / "configs" / "equation_search.yaml")
    steps = SimpleNamespace(equation=eq, global_rf=SimpleNamespace(split_threshold_mm2=350.0),
                            search=SimpleNamespace(group_size=5, spread_velocity_mm_s=50.0, spread_depth_mm=1.0, spread_log10_area=0.5, search_steps=50000))
    return RP.head_html(None, steps, 1363, 22, "<div>box</div>"), eq


def test_template_has_none_of_the_old_phrasings_and_no_hard_coded_run_counts():
    text = RP.TEMPLATE.read_text(encoding="utf-8")
    for phrase in OLD_PHRASES:
        assert phrase not in text, phrase
    for hard in ("95th percentile of 19", "all 22 neuron", "all 19 runs", "with 19 shuffles", "p is 0.05"):
        assert hard not in text, hard
    for ph in ("__NSHUF__", "__NUNITS__", "__PMIN__"):
        assert ph in text, ph


def test_head_defines_iff_and_explains_each_term_with_purpose_and_example():
    head, eq = _head()
    vis = RP.visible_text(head)
    assert "instantaneous firing frequency (IFF" in vis and vis.index("instantaneous firing frequency (IFF") < vis.index("Max raw IFF")
    for term in ("Held-out score", "Selection redone in each fold", "Log-link Gamma model", "One-standard-error rule", "Pair term", "Gaussian-process reference score", "z and u"):
        assert term in vis, term
    assert vis.count("Purpose:") >= 3 and vis.count("Example:") >= 7
    assert f"split into {eq.cv.parts} parts" in vis
    RP.check_page_text(head.replace("__SRC__", "src").replace("__NRF__", "1363"), ("tier ", "fix__", "footseed", "vLIN", "run_chain"), [])


# ---------------------------------------------------------------- render-check fixes (2026-11-24): fit counter, wrapped annotations, equation footnote
def _cfg(no_outline=("ST16-03 tap",), excluded=()):
    return SimpleNamespace(expected=SimpleNamespace(no_small_outline_units=[SimpleNamespace(unit=u, reason="r") for u in no_outline],
                                                    excluded_fits=[SimpleNamespace(unit=u, outcome=o, reason=why) for u, o, why in excluded]))


def test_not_fitted_names_the_outcomes_without_a_fit_and_the_declared_reason():
    outs = ["a", "b", "c"]
    units = ["U1 tap", "ST16-03 tap"]
    need = {"U1 tap||a", "U1 tap||b", "U1 tap||c", "ST16-03 tap||a"}
    assert RP.not_fitted(_cfg(), units, outs, need) == [{"label": "ST16-03 tap", "n": 2, "reason": "no reference outline"}]
    assert RP.not_fitted(_cfg(no_outline=(), excluded=[("U1 tap", "b", "too few")]), ["U1 tap"], outs, {"U1 tap||a", "U1 tap||c"}) == [{"label": "U1 tap", "n": 1, "reason": "too few"}]


def test_a_missing_fit_without_a_declared_reason_raises():
    with pytest.raises(ValueError, match="without a declared reason"):
        RP.not_fitted(_cfg(no_outline=()), ["U1 tap"], ["a", "b"], {"U1 tap||a"})


def test_equation_footnote_says_neuron_x_contact_type():
    out = RP._plain_fit_text({"a": ["exp(1), z in SDs of the unit (area on log10)"], "n": 3})
    assert out == {"a": ["exp(1), z in SDs of this neuron × contact type (area on log10)"], "n": 3}


def test_template_counter_counts_fits_made_and_annotations_wrap():
    t = RP.TEMPLATE.read_text(encoding="utf-8")
    c = t[t.index("function counterHtml()"):t.index("function chanceLine()")]
    assert "PAY.units.length" not in c.replace("PAY.units.length*PAY.outcomes.length", "") and "fits made" in c and "PAY.notFitted" in c
    assert "so cells" not in RP.head_html.__code__.co_consts.__str__()
    assert "fit hidden:<br>held-out" in t and "fewer than 20 RFs:<br>no joint equation,<br>no contours" in t
