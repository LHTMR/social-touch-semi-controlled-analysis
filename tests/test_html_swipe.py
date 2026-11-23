"""Size check and HTML structure of scripts/_html_swipe.py."""
import importlib.util
from pathlib import Path

import pytest
from matplotlib.figure import Figure

_p = Path(__file__).resolve().parents[1] / "scripts" / "_html_swipe.py"
_spec = importlib.util.spec_from_file_location("html_swipe", _p)
sw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sw)


def _img(size=sw.FIG_SIZE) -> str:
    fig, ax, _ = sw.new_map_figure(with_colorbar=False, figsize=size)
    ax.plot([0, 1], [0, 1])
    return sw.png_b64(fig)


def test_png_size_read_from_header():
    assert sw.png_size(_img()) == (660, 500)
    assert sw.png_size(_img((3.0, 2.0))) == (300, 200)


def test_not_a_png_raises():
    with pytest.raises(ValueError, match="not a PNG"):
        sw.png_size("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")


def test_different_pixel_size_raises():
    with pytest.raises(ValueError, match="differ in pixel size"):
        sw.swipe_block({"A": _img(), "B": _img((3.0, 2.0))}, "A", "B", "cap", "alt")


def test_layout_engine_refused():
    fig = Figure(figsize=(3, 2), layout="tight")
    with pytest.raises(ValueError, match="layout engine"):
        sw.png_b64(fig)


def test_bad_defaults_raise():
    imgs = {"A": _img(), "B": _img()}
    with pytest.raises(ValueError):
        sw.swipe_block(imgs, "A", "C", "c", "a")
    with pytest.raises(ValueError):
        sw.swipe_block(imgs, "A", "A", "c", "a")
    with pytest.raises(ValueError):
        sw.swipe_block({"A": _img()}, "A", "A", "c", "a")


def test_two_variants_structure_no_selects():
    h = sw.swipe_block({"A": _img(), "B": _img()}, "A", "B", "Caption <x>", "alt")
    assert h.count("<img ") == 2 and "swipe-range" in h and "swipe-line" in h and "swipe-handle" in h
    assert "<select" not in h
    assert "Caption &lt;x&gt;" in h and "Left of the line: A. Right of the line: B." in h
    assert "aspect-ratio:660/500" in h


def test_three_variants_have_two_selects_with_defaults():
    h = sw.swipe_block({"0 %": _img(), "10 %": _img(), "25 %": _img()}, "10 %", "25 %", "c", "alt")
    assert h.count("<img ") == 3 and h.count("<select") == 2
    assert "class='swipe-l'" in h and "class='swipe-r'" in h
    assert h.count(" selected>") == 2
    assert "data-left='10 %'" in h and "data-right='25 %'" in h


def test_head_is_self_contained():
    head = sw.swipe_head()
    assert "<script" in head and "<style" in head
    assert "http://" not in head and "https://" not in head and "src=" not in head
    assert "pointerdown" in head
