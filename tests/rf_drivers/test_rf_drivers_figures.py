"""The figure stage end to end on synthetic sessions: files written off-screen, in the output folder only."""
import dataclasses

import matplotlib
import numpy as np
import pandas as pd
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.figures import (
    FIGURE_FORMATS, _mask_outline, across_neuron_figure, iff_statistic_figure, neuron_map_figure, save_figure,
)
from analysis.rf_drivers.flows import (
    FIGURE_DIRNAME, IFF_DESCRIPTOR_TABLE, IFF_DIRNAME, NEURON_DIRNAME, NEURON_TABLE, run_descriptive_maps,
    run_figures, run_iff_statistics, run_neuron_table,
)
from analysis.rf_drivers.simulate import write_synthetic_dataset
from rf_drivers_fixtures import SCAN_CUT, SMALL_FIELD, descriptive_specs


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    by_id = {spec.session_id: spec for spec in descriptive_specs()}
    root = tmp_path_factory.mktemp("rf_drivers_figures")
    config = load_config(write_synthetic_dataset(root, (by_id[SMALL_FIELD], by_id[SCAN_CUT]),
                                                 load_config(DEFAULT_CONFIG_PATH)))
    layer = dataclasses.replace(config.descriptive_maps, cell_families=("gesture", "direction"),
                                support_min_touch_fraction_sensitivity=(0.0,), smoothing_sigma_sensitivity_mm=(3.0,))
    config = dataclasses.replace(config, descriptive_maps=layer)
    with pytest.raises(FileNotFoundError, match="run the stage 'descriptive' first"):
        run_figures(config, overwrite=False)
    run_descriptive_maps(config, overwrite=False, with_intervals=True, n_workers=1)
    run_neuron_table(config, overwrite=False)
    with pytest.raises(FileNotFoundError, match="run the stage 'iff_statistics' first"):
        run_figures(config, overwrite=False)
    run_iff_statistics(config, overwrite=False, n_workers=1)
    before = {p for p in config.data_root.rglob("*") if p.is_file()}
    written = run_figures(config, overwrite=False)
    after = {p for p in config.data_root.rglob("*") if p.is_file()}
    return config, written, after - before


def test_figures_are_written_off_screen_as_png_and_pdf(run):
    config, written, new_files = run
    assert matplotlib.get_backend().lower() == "agg"
    folder = config.output_dir(FIGURE_DIRNAME)
    assert set(written) == new_files and all(path.parent == folder for path in written)
    names = {path.name for path in written}
    for session_id in (SMALL_FIELD, SCAN_CUT):
        for contactor in ("one-finger-tip", "whole-hand"):
            for extension in FIGURE_FORMATS:
                assert f"{session_id}_maps_{contactor}_gesture.{extension}" in names
        assert f"{session_id}_maps_one-finger-tip_direction_speed.png" in names
    for subset in ("all", "tap", "stroke"):
        assert {f"across_neurons_{subset}.png", f"across_neurons_{subset}.pdf",
                f"iff_statistics_{subset}.png", f"iff_statistics_{subset}.pdf"} <= names
    assert all(path.stat().st_size > 5000 for path in written if path.suffix in (".png", ".pdf"))
    with pytest.raises(FileExistsError):
        run_figures(config, overwrite=False)


def test_figure_functions_refuse_what_they_cannot_draw(run, tmp_path):
    config, _, _ = run
    neurons = pd.read_csv(config.output_dir(NEURON_DIRNAME) / NEURON_TABLE)
    iff_rows = pd.read_csv(config.output_dir(IFF_DIRNAME) / IFF_DESCRIPTOR_TABLE)
    with pytest.raises(ValueError, match="no column"):
        across_neuron_figure(neurons, subset="all", curvature_column="rf_k1_median_r99")
    with pytest.raises(ValueError, match="no column 'direction_area_0.5'"):
        across_neuron_figure(neurons, subset="direction", curvature_column="rf_k1_median_r8")
    with pytest.raises(ValueError, match="No colour"):
        across_neuron_figure(neurons.assign(unit_type="C"), subset="all", curvature_column="rf_k1_median_r8")
    with pytest.raises(ValueError, match="No per-statistic row"):
        iff_statistic_figure(iff_rows, neurons, contactor="two finger pads", subset="all", descriptors=("peak_hz",))
    with pytest.raises(ValueError, match="is missing"):
        iff_statistic_figure(iff_rows, neurons, contactor="one finger tip", subset="all", descriptors=("nothing",))
    with pytest.raises(ValueError, match="At least one subset"):
        neuron_map_figure(np.zeros((3, 2)), np.array([[0, 1, 2]]), {}, iff_rows, session_id=SMALL_FIELD,
                          contactor="one finger tip", subsets=(), title="")
    with pytest.raises(ValueError, match="has no descriptive map"):
        neuron_map_figure(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([[0, 1, 2]]), {}, iff_rows,
                          session_id=SMALL_FIELD, contactor="one finger tip", subsets=("all",), title="")
    figure = across_neuron_figure(neurons, subset="all", curvature_column="rf_k1_median_r8")
    with pytest.raises(FileNotFoundError):
        save_figure(figure, tmp_path / "absent", "figure", overwrite=False)
    paths = save_figure(figure, tmp_path, "figure", overwrite=False)
    assert [path.suffix for path in paths] == [".png", ".pdf"] and all(path.is_file() for path in paths)


def test_mask_outline_known_answer():
    # Two triangles sharing the edge 1-2; the mask holds the first triangle only.
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    outline = _mask_outline(faces, np.array([True, True, True, False]))
    assert sorted(map(tuple, outline.tolist())) == [(0, 1), (0, 2), (1, 2)]
    everything = _mask_outline(faces, np.ones(4, dtype=bool))
    assert sorted(map(tuple, everything.tolist())) == [(0, 1), (0, 2), (1, 3), (2, 3)]
    assert len(_mask_outline(faces, np.zeros(4, dtype=bool))) == 0
