"""Draw the gallery prototypes and their comparison pages.

Usage, from the repository with ``PYTHONPATH=src``:

    python -m analysis.touch_response_curves.figures.build_galleries A P01 P03
    python -m analysis.touch_response_curves.figures.build_galleries A B C --redraw

The environment variable TOUCH_RESPONSE_GALLERY_ROOT names the folder the galleries are drawn into (no default).

Arguments name galleries (A, B, C) and, after a gallery, prototype ids. A gallery with no
id draws all its prototypes. An existing PNG raises unless ``--redraw`` is given, so an
earlier round is never overwritten by accident. Pages are always rewritten.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from _vendor.path_tools import get_project_data_root

from analysis.pipeline.output_dirs import CROSS_TOUCH_RESPONSE_CURVES, analysed_dir
from analysis.touch_response_curves.figures.common import Gallery, draw_prototype, load_gallery_tables
from analysis.touch_response_curves.figures.gallery_pages import write_index_html, write_proposals_markdown
from analysis.touch_response_curves.figures.result_a_protos import GALLERY as GALLERY_A
from analysis.touch_response_curves.figures.result_b_protos import GALLERY as GALLERY_B
from analysis.touch_response_curves.figures.result_c_protos import GALLERY as GALLERY_C

_REDRAW_FLAG = "--redraw"
GALLERY_ROOT_VARIABLE = "TOUCH_RESPONSE_GALLERY_ROOT"   # the folder the galleries are drawn into; there is no built-in default folder


def _missing_gallery_root() -> Path:
    raise RuntimeError(f"environment variable {GALLERY_ROOT_VARIABLE} must name the folder the galleries are drawn into")


def _galleries_and_ids_from_arguments(arguments: list[str], galleries: dict[str, Gallery]) -> dict[str, list[str]]:
    """Return the prototype ids asked for per gallery; an empty list means all of them."""
    asked: dict[str, list[str]] = {}
    current = None
    for argument in arguments:
        if argument in galleries:
            current = argument
            asked.setdefault(current, [])
        elif current is None:
            raise ValueError(f"Name a gallery from {sorted(galleries)} before {argument!r}")
        else:
            known = [prototype.id for prototype in galleries[current].prototypes]
            if argument not in known:
                raise ValueError(f"{argument!r} is not a prototype of gallery {current}: {known}")
            asked[current].append(argument)
    if not asked:
        raise ValueError(f"Name at least one gallery from {sorted(galleries)}")
    return asked


def main(arguments: list[str]) -> None:
    # ---------------- Configuration ----------------
    database_path = get_project_data_root()
    gallery_root = Path(os.environ[GALLERY_ROOT_VARIABLE]) if os.environ.get(GALLERY_ROOT_VARIABLE) else _missing_gallery_root()
    figure_width_pt = 456.0  # The figure procedure's stated journal width; no journal is chosen yet.
    # -----------------------------------------------

    allow_overwrite = _REDRAW_FLAG in arguments
    galleries = {gallery.result_key: gallery for gallery in (GALLERY_A, GALLERY_B, GALLERY_C)}
    asked = _galleries_and_ids_from_arguments([item for item in arguments if item != _REDRAW_FLAG], galleries)

    tables = load_gallery_tables(analysed_dir(database_path, CROSS_TOUCH_RESPONSE_CURVES))
    for key, ids in asked.items():
        gallery = galleries[key]
        folder = gallery_root / gallery.folder_name
        for prototype in gallery.prototypes:
            if ids and prototype.id not in ids:
                continue
            path = draw_prototype(prototype, tables, figure_width_pt, folder, allow_overwrite)
            print(f"[{key}] {path}", flush=True)
        write_index_html(gallery, tables, folder, figure_width_pt)
        write_proposals_markdown(gallery, tables, folder, figure_width_pt)


if __name__ == "__main__":
    main(sys.argv[1:])
