"""Completion record of a stage output folder (analysis.pipeline.stage_state)."""
from __future__ import annotations

import json

import pytest

from analysis.pipeline import stage_state as SS

KEY, OTHER = "a" * 64, "b" * 64


def test_empty_folder_runs_then_finishes_then_skips(tmp_path):
    f = tmp_path / "stage"
    assert SS.begin(f, KEY, force=False) is SS.Decision.RUN
    assert (f / SS.PROGRESS_NAME).is_file()
    SS.finish(f, KEY, {"n": 3})
    assert not (f / SS.PROGRESS_NAME).exists()
    assert SS.read_info(f) == {"input_key": KEY, "n": 3}
    assert SS.begin(f, KEY, force=False) is SS.Decision.SKIP


def test_finished_output_of_other_inputs_raises_unless_forced(tmp_path):
    f = tmp_path / "stage"
    SS.begin(f, KEY, False)
    SS.finish(f, KEY, {})
    with pytest.raises(FileExistsError, match="different inputs"):
        SS.begin(f, OTHER, False)
    assert SS.begin(f, OTHER, True) is SS.Decision.RUN
    assert list(f.iterdir()) == [f / SS.PROGRESS_NAME]
    (f / "sub").mkdir()
    (f / "sub" / "x.txt").write_text("x", encoding="utf-8")
    assert SS.begin(f, OTHER, True) is SS.Decision.RUN
    assert list(f.iterdir()) == [f / SS.PROGRESS_NAME]


def test_unfinished_work_resumes_only_when_resumable_and_same_key(tmp_path):
    f = tmp_path / "stage"
    SS.begin(f, KEY, False)
    (f / "partial.json").write_text("{}", encoding="utf-8")
    assert SS.begin(f, KEY, False, resumable=True) is SS.Decision.RESUME
    with pytest.raises(FileExistsError, match="cannot be resumed"):
        SS.begin(f, KEY, False, resumable=False)
    with pytest.raises(FileExistsError, match="different inputs"):
        SS.begin(f, OTHER, False, resumable=True)


def test_folder_with_unknown_content_is_refused(tmp_path):
    f = tmp_path / "stage"
    f.mkdir()
    (f / "x.txt").write_text("?", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to guess"):
        SS.begin(f, KEY, False)


def test_finish_refuses_its_own_key_in_the_body_and_read_info_needs_a_finished_stage(tmp_path):
    f = tmp_path / "stage"
    SS.begin(f, KEY, False)
    with pytest.raises(FileNotFoundError, match="has not finished"):
        SS.read_info(f)
    with pytest.raises(ValueError, match="input_key"):
        SS.finish(f, KEY, {"input_key": "x"})


def test_canonical_hash_ignores_dict_order_and_sees_values():
    assert SS.canonical_hash({"a": 1, "b": [1, 2]}) == SS.canonical_hash({"b": [1, 2], "a": 1})
    assert SS.canonical_hash({"a": 1}) != SS.canonical_hash({"a": 2})


def test_file_sha256(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    assert SS.file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert json.loads(json.dumps(SS.canonical_hash([1]))) == SS.canonical_hash([1])
