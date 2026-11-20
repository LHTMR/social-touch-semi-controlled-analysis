"""Join keys and the interpolation flag never become per-touch features.

``contact_points_is_interpolated`` is a bool column, and pandas counts bool as
numeric, so every "all numeric columns" feature path would aggregate it into
``contact_points_is_interpolated_mean`` & co. The positional join key
``block_row`` and the Kinect ``frame_index`` are row numbers. All three are
denylisted in ``FRAME_NON_FEATURE_COLUMNS``, which every numeric-discovery path
(statistical extractor, batched extraction, IFF-windowed extractors) consults;
clustering discovers its features from the extracted columns, so it inherits the
exclusion. Synthetic frames only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis.touch_analytics.non_feature_columns import FRAME_NON_FEATURE_COLUMNS  # noqa: E402
from analysis.touch_analytics.representation.feature_characterization.statistical import (  # noqa: E402
    StatisticalExtractor,
)
from analysis.touch_analytics.extraction_pipeline import (  # noqa: E402
    _extract_statistical_batch,
)
from analysis.touch_analytics.representation.feature_characterization import (  # noqa: E402
    MeanDuringIffExtractor,
)

_KEYS_AND_FLAGS = ("contact_points_is_interpolated", "block_row", "frame_index")


def _touch_frame() -> pd.DataFrame:
    n = 6
    return pd.DataFrame({
        "block_order_id": ["04"] * n,
        "trial_id": [1] * n,
        "single_touch_id": [1] * n,
        "gesture_type": ["tap"] * n,
        "contact_depth": np.linspace(0.0, 2.5, n),
        "contact_area": np.linspace(1.0, 10.0, n),   # the depth and area means run over contact rows (contact_area > 0): the frame must carry the area
        "Nerve_freq": [0.0, 10.0, 20.0, 0.0, 30.0, 0.0],
        "Nerve_spike": [0, 1, 1, 0, 1, 0],
        "contact_points_is_interpolated": [False, True, True, True, False, True],
        "block_row": np.arange(100, 100 + n),
        "frame_index": [7, 7, 7, 8, 8, 8],
    })


@pytest.mark.parametrize("column", _KEYS_AND_FLAGS)
def test_the_column_is_denylisted(column):
    assert column in FRAME_NON_FEATURE_COLUMNS


def test_bool_flag_would_otherwise_count_as_numeric():
    """The premise of the leak: pandas treats bool as numeric."""
    assert pd.api.types.is_numeric_dtype(_touch_frame()["contact_points_is_interpolated"])


def test_statistical_extractor_emits_no_feature_for_them():
    row = StatisticalExtractor().extract(_touch_frame(), {"aggregations": ["mean", "max"]})
    assert "contact_depth_mean" in row
    leaked = [k for k in row if k.startswith(_KEYS_AND_FLAGS)]
    assert leaked == []


def test_batched_extraction_emits_no_feature_for_them():
    result = _extract_statistical_batch(_touch_frame(), ["mean", "std"], True, "S1")
    columns = [c for frame in result.values() for c in frame.columns]
    assert "contact_depth_mean" in columns
    assert [c for c in columns if c.startswith(_KEYS_AND_FLAGS)] == []


def test_iff_windowed_extractor_emits_no_feature_for_them():
    row = MeanDuringIffExtractor().extract(_touch_frame(), {})
    assert any(k.startswith("contact_depth") for k in row)
    assert [k for k in row if k.startswith(_KEYS_AND_FLAGS)] == []
