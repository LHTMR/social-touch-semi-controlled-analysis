"""Which input files a session reads (configs/session_input_variants.yaml): the manually aligned ones for declared sessions, the unlabelled ones otherwise."""

from pathlib import Path

import pytest

from analysis.pipeline import session_input_variant as siv
from analysis.pipeline.session_discovery import discover_input_items
from analysis.pipeline.shared_constants import session_id_from_path
from analysis.receptive_field_mapping.data.interpolated_contacts import depth_blocks_dir_for
from analysis.receptive_field_mapping.data.rf_data_loader import resolve_forearm_ply

ALIGNED = "2022-06-14_ST13-03"      # declared
PLAIN = "2022-01-01_ST99-99"        # not declared (a made-up session: all 11 real sessions are declared in the final run)
TOKEN = "manually-aligned"


def _csv(d: Path, sid: str, token: bool) -> Path:
    name = f"{sid}_{TOKEN}_semicontrolled_aggregated_session.csv" if token else f"{sid}_semicontrolled_aggregated_session.csv"
    (d / name).write_text("x\n", encoding="utf-8")
    return d / name


def test_all_eleven_sessions_are_declared_and_a_made_up_one_is_not():
    sessions = ["2022-06-14_ST13-01", "2022-06-14_ST13-02", "2022-06-14_ST13-03", "2022-06-15_ST14-01", "2022-06-15_ST14-02", "2022-06-15_ST14-04",
                "2022-06-17_ST16-02", "2022-06-17_ST16-03", "2022-06-17_ST16-05", "2022-06-22_ST18-01", "2022-06-22_ST18-04"]
    assert all(siv.is_manually_aligned(s) for s in sessions) and siv.is_manually_aligned(ALIGNED)
    assert not siv.is_manually_aligned(PLAIN)


def test_declared_session_reads_only_the_aligned_csv_even_when_both_exist(tmp_path):
    d = tmp_path / ALIGNED
    d.mkdir()
    plain = _csv(d, ALIGNED, token=False)
    aligned = _csv(d, ALIGNED, token=True)
    assert siv.aggregated_session_csv_in(d) == aligned != plain


def test_declared_session_with_only_the_unlabelled_csv_is_not_ready_never_picked(tmp_path):
    d = tmp_path / ALIGNED
    d.mkdir()
    _csv(d, ALIGNED, token=False)
    assert siv.aggregated_session_csv_in(d) is None
    assert discover_input_items({d: tmp_path}) == []


def test_undeclared_session_reads_the_unlabelled_csv(tmp_path):
    d = tmp_path / PLAIN
    d.mkdir()
    plain = _csv(d, PLAIN, token=False)
    assert siv.aggregated_session_csv_in(d) == plain


def test_undeclared_session_with_an_aligned_csv_raises(tmp_path):
    d = tmp_path / PLAIN
    d.mkdir()
    _csv(d, PLAIN, token=False)
    _csv(d, PLAIN, token=True)
    with pytest.raises(ValueError, match="not declared"):
        siv.aggregated_session_csv_in(d)


def test_unexpected_csv_name_raises(tmp_path):
    d = tmp_path / PLAIN
    d.mkdir()
    (d / "other_semicontrolled_aggregated_session.csv").write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected"):
        siv.aggregated_session_csv_in(d)


def test_session_id_drops_the_token_only_for_declared_sessions():
    assert session_id_from_path(Path(f"{ALIGNED}_{TOKEN}_semicontrolled_aggregated_session.csv")) == ALIGNED
    assert session_id_from_path(Path(f"{PLAIN}_semicontrolled_aggregated_session.csv")) == PLAIN
    with pytest.raises(ValueError, match="not declared"):
        session_id_from_path(Path(f"{PLAIN}_{TOKEN}_semicontrolled_aggregated_session.csv"))


def test_forearm_ply_is_the_aligned_one_for_declared_sessions(tmp_path):
    d = tmp_path / ALIGNED
    d.mkdir()
    (d / f"{ALIGNED}_forearm.ply").write_text("p", encoding="utf-8")
    assert resolve_forearm_ply(d, ALIGNED) is None            # the unlabelled PLY alone is never picked
    (d / f"{ALIGNED}_{TOKEN}_forearm.ply").write_text("p", encoding="utf-8")
    assert resolve_forearm_ply(d, ALIGNED).name == f"{ALIGNED}_{TOKEN}_forearm.ply"


def test_depth_blocks_dir_is_the_aligned_stage_for_declared_sessions(tmp_path):
    cdf = {"blocks_stage_dir": "blocks_contact_interpolated"}
    for sid, stage in ((ALIGNED, "blocks_manually_aligned"), (PLAIN, "blocks_contact_interpolated")):
        root = tmp_path / sid
        (root / "blocks_manually_aligned").mkdir(parents=True)
        (root / "blocks_contact_interpolated").mkdir()
        assert depth_blocks_dir_for(root, cdf, "test") == root / stage
