# representation/feature_characterization/statistical.py
import pandas as pd
import numpy as np
from .base import FeatureExtractor
from analysis.touch_analytics.contact_rows import CONTACT_ROW_MEAN_COLUMNS, contact_row_mask
from analysis.touch_analytics.non_feature_columns import FRAME_NON_FEATURE_COLUMNS

try:
    from scipy.stats import skew as _scipy_skew
except ImportError:
    _scipy_skew = None

_DEFAULT_AGGREGATIONS = ['mean', 'median', 'std', 'min', 'max', 'range', 'skewness']


class StatisticalExtractor(FeatureExtractor):
    """
    Generic aggregator: discovers all numeric columns in the input and
    summarizes each with configurable statistical aggregations.

    The ``mean`` of the depth and area columns (contact_rows.CONTACT_ROW_MEAN_COLUMNS) runs over the contact rows of the
    single touch only (contact_area > 0), the same rule as the batch path of the extraction pipeline; a single touch
    without a contact row gets NaN. Every other aggregation and column uses all rows.
    """

    def extract(self, group: pd.DataFrame, config: dict) -> dict:
        aggregations = config.get('aggregations', _DEFAULT_AGGREGATIONS)

        numeric_cols = [
            col for col in group.columns
            if col not in FRAME_NON_FEATURE_COLUMNS
            and pd.api.types.is_numeric_dtype(group[col])
        ]

        contact = contact_row_mask(group) if any(c in CONTACT_ROW_MEAN_COLUMNS for c in numeric_cols) else None
        row = {}
        for col in numeric_cols:
            series = group[col]
            for agg in aggregations:
                if agg == 'mean':
                    row[f'{col}_mean'] = series[contact].mean() if col in CONTACT_ROW_MEAN_COLUMNS else series.mean()
                elif agg == 'median':
                    row[f'{col}_median'] = series.median()
                elif agg == 'std':
                    row[f'{col}_std'] = series.std(ddof=1)
                elif agg == 'min':
                    row[f'{col}_min'] = series.min()
                elif agg == 'max':
                    row[f'{col}_max'] = series.max()
                elif agg == 'range':
                    row[f'{col}_range'] = series.max() - series.min()
                elif agg == 'skewness':
                    if _scipy_skew is not None:
                        row[f'{col}_skewness'] = float(_scipy_skew(series.dropna()))
                    else:
                        row[f'{col}_skewness'] = np.nan
        return row
