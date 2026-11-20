"""Strict loading of cluster_description.json (shared by RF visualization and metrics)."""

import json

import pytest

from analysis.receptive_field_mapping.data.rf_extraction_io import (
    load_cluster_description as _load_cluster_description,
)


def test_valid_description_loads(tmp_path):
    path = tmp_path / "cluster_description.json"
    path.write_text(json.dumps({"cluster_label": "3", "n_touches": 5}))
    assert _load_cluster_description(path) == {"cluster_label": "3", "n_touches": 5}


def test_malformed_json_raises_naming_path(tmp_path):
    path = tmp_path / "cluster_description.json"
    path.write_text("{not valid json")
    with pytest.raises(ValueError, match="malformed JSON") as excinfo:
        _load_cluster_description(path)
    assert str(path) in str(excinfo.value)


def test_missing_file_raises_naming_path(tmp_path):
    path = tmp_path / "cluster_description.json"
    with pytest.raises(FileNotFoundError) as excinfo:
        _load_cluster_description(path)
    assert str(path) in str(excinfo.value)


def test_non_object_payload_raises(tmp_path):
    path = tmp_path / "cluster_description.json"
    path.write_text("[1, 2]")
    with pytest.raises(ValueError, match="must be a JSON object"):
        _load_cluster_description(path)


def test_missing_cluster_label_raises(tmp_path):
    path = tmp_path / "cluster_description.json"
    path.write_text(json.dumps({"n_touches": 5}))
    with pytest.raises(ValueError, match="cluster_label"):
        _load_cluster_description(path)
