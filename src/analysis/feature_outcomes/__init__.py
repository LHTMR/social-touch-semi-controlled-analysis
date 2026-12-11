"""Stage glue of the groups-of-5 feature-outcome chain: inputs manifest, stages, collected tables, verify step and results page.

The numerics live in the step packages (touch_analytics.single_touch, receptive_field_mapping.global_rf and .groups, equation_search); this package only
connects them to the DAG output folders, counts everything that is dropped or skipped and checks the result.
"""
