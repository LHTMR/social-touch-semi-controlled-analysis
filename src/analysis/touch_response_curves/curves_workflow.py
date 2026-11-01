"""Run the stage: input → fits → summary → tally → sentences → sentence check.

Idempotency lives here, not in the steps: existing outputs are never overwritten unless
the caller forces it. Outputs from the same input and config are kept as they are, and
outputs from anything else raise.
"""

from __future__ import annotations

import json
from pathlib import Path

from analysis.touch_response_curves.curve_config import CurvesConfig
from analysis.touch_response_curves.curve_output_names import ALL_OUTPUT_FILENAMES, RUN_META_FILENAME
from analysis.touch_response_curves.run_curves import run_curve_fits
from analysis.touch_response_curves.sentence_check import check_sentences_against_tables
from analysis.touch_response_curves.tally import write_tally_and_sentences
from analysis.touch_response_curves.touch_table import load_no_contact_touches, load_touch_table


def _outputs_match_config(output_dir: Path, config: CurvesConfig, existing: list[str]) -> bool:
    """Return whether a complete earlier run used this config and this input hash."""
    if len(existing) != len(ALL_OUTPUT_FILENAMES):
        return False
    with open(output_dir / RUN_META_FILENAME, encoding="utf-8") as handle:
        meta = json.load(handle)
    return meta["input_sha256"] == config.expectation.sha256 and meta["config"] == config.as_plain_data


def run_touch_response_curves_stage(config: CurvesConfig, output_dir: Path, force_processing: bool) -> list[Path]:
    """Run the whole stage into ``output_dir`` and return the paths of its outputs."""
    output_dir = Path(output_dir)
    output_paths = [output_dir / name for name in ALL_OUTPUT_FILENAMES]
    existing = [path.name for path in output_paths if path.exists()]
    if existing and not force_processing:
        if _outputs_match_config(output_dir, config, existing):
            print(f"[touch response curves] Outputs are current, nothing to do: {output_dir}", flush=True)
            return output_paths
        raise FileExistsError(
            f"{output_dir} already holds {existing} from a different config or an incomplete run. "
            "Set force_processing to overwrite them, or move them first."
        )

    # Removed first, so a run that fails midway cannot leave a marker of completeness.
    (output_dir / RUN_META_FILENAME).unlink(missing_ok=True)
    table = load_touch_table(config.touch_table_path, config.expectation)
    no_contact = load_no_contact_touches(config.no_contact_touches_path, table, config.expectation)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_curve_fits(
        table,
        no_contact,
        config.columns,
        config.fit_settings,
        config.compute,
        config.expectation.sha256,
        config.as_plain_data,
        output_dir,
    )
    write_tally_and_sentences(output_dir, config.bands, config.sentences)
    counts = check_sentences_against_tables(output_dir, config.bands, config.sentences)
    print(f"[touch response curves] Sentence check passed: {counts}", flush=True)
    return output_paths
