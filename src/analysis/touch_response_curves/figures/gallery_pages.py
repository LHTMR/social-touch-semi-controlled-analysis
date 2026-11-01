"""Write a gallery's comparison pages: index.html and proposals.md.

Every candidate stays on the page, whatever its rank. A prototype that has no PNG yet, or
a page text with a forbidden word, raises.
"""

from __future__ import annotations

import html
from pathlib import Path

from analysis.touch_response_curves.figures.common import Gallery, GalleryTables, raise_on_forbidden_terms

_PAGE_STYLE = """
body { font-family: Arial, sans-serif; margin: 24px; color: #222; max-width: 1200px; }
h1 { font-size: 20px; } h2 { font-size: 16px; margin-top: 28px; }
.controls { position: sticky; top: 0; background: #fff; padding: 8px 0; border-bottom: 1px solid #ccc; z-index: 2; }
.controls label { margin-right: 18px; font-size: 14px; }
figure { margin: 22px 0 34px; border-bottom: 1px solid #e6e6e6; padding-bottom: 18px; }
figure img { display: block; width: 100%; max-width: 1000px; height: auto; border: 1px solid #eee; }
body.print-size figure img { width: 6.333in; max-width: 6.333in; }
body.greyscale figure img { filter: grayscale(100%); }
figcaption { font-size: 14px; line-height: 1.4; margin-top: 8px; max-width: 1000px; }
.id { font-weight: bold; font-size: 16px; }
.path { font-family: Consolas, monospace; font-size: 12px; color: #555; word-break: break-all; }
.rank { color: #0072B2; font-weight: bold; }
ul { line-height: 1.45; font-size: 14px; }
"""

_PAGE_SCRIPT = """
for (const name of ['print-size', 'greyscale']) {
  document.getElementById(name).addEventListener('change', event => {
    document.body.classList.toggle(name, event.target.checked);
  });
}
"""


def _raise_unless_all_drawn(gallery: Gallery, folder: Path) -> None:
    missing = [prototype.file_name for prototype in gallery.prototypes if not (folder / prototype.file_name).is_file()]
    if missing:
        raise FileNotFoundError(f"Gallery {gallery.result_key} has no PNG yet for {missing} in {folder}")


def _rank_by_id(gallery: Gallery) -> dict[str, int]:
    return {choice.prototype_id: rank for rank, choice in enumerate(gallery.ranking, start=1)}


def write_index_html(gallery: Gallery, tables: GalleryTables, folder: Path, width_pt: float) -> Path:
    """Write the contact sheet, with each prototype's id, caption and absolute path."""
    folder = Path(folder)
    _raise_unless_all_drawn(gallery, folder)
    ranks = _rank_by_id(gallery)
    figures = []
    for prototype in gallery.prototypes:
        rank = ranks.get(prototype.id)
        rank_text = f' <span class="rank">rank {rank}</span>' if rank else ""
        absolute = folder / prototype.file_name
        figures.append(
            f'<figure id="{prototype.id}"><img src="{html.escape(prototype.file_name)}" alt="{prototype.id}">'
            f'<figcaption><span class="id">{prototype.id}</span>{rank_text} '
            f"{html.escape(prototype.caption)}"
            f'<div class="path">{html.escape(str(absolute))}</div></figcaption></figure>'
        )
    messages = "".join(f"<li>{html.escape(message)}</li>" for message in gallery.key_messages(tables))
    page = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(gallery.title)}</title><style>{_PAGE_STYLE}</style></head><body>"
        f"<h1>{html.escape(gallery.title)}</h1>"
        f"<p>{html.escape(gallery.claim_check)}</p><ul>{messages}</ul>"
        '<div class="controls">'
        f'<label><input type="checkbox" id="print-size"> real print size ({width_pt:.0f} pt wide)</label>'
        '<label><input type="checkbox" id="greyscale"> greyscale</label></div>'
        f"{''.join(figures)}<script>{_PAGE_SCRIPT}</script></body></html>"
    )
    raise_on_forbidden_terms(
        " ".join([gallery.title, gallery.claim_check, *(p.caption for p in gallery.prototypes)]),
        tables.config.sentences.forbidden_terms,
        f"{gallery.result_key} index.html",
    )
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def _prototype_row(prototype, rank: int | None) -> str:
    cells = [
        str(rank) if rank else "not ranked",
        prototype.id,
        f"{prototype.height_pt:.0f} pt",
        prototype.encoding,
        prototype.keeps,
        prototype.loses,
        prototype.sparse_levels,
        prototype.greyscale,
        prototype.precedent,
    ]
    return "| " + " | ".join(cells) + " |"


def write_proposals_markdown(gallery: Gallery, tables: GalleryTables, folder: Path, width_pt: float) -> Path:
    """Write the claim check, the ranked advice and one table row per prototype."""
    folder = Path(folder)
    _raise_unless_all_drawn(gallery, folder)
    ranks = _rank_by_id(gallery)
    by_id = {prototype.id: prototype for prototype in gallery.prototypes}
    lines = [
        f"# Proposals, {gallery.title}",
        "",
        f"Prototype stage, PNG only, {width_pt:.0f} pt wide. The ranking is advice, not a filter: "
        "every candidate stays in the gallery and no figure is final until the researcher says so.",
        "",
        "## Claim check, made before drawing",
        "",
        gallery.claim_check,
        "",
        "## Key messages checked in the data",
        "",
        *(f"- {message}" for message in gallery.key_messages(tables)),
        "",
        "## What I would keep, ranked",
        "",
    ]
    for rank, choice in enumerate(gallery.ranking, start=1):
        lines.append(f"{rank}. **{choice.prototype_id}** ({by_id[choice.prototype_id].file_name}): {choice.reason}")
    lines.extend(["", "## Problems that affect every prototype", ""])
    lines.extend(f"- {note}" for note in gallery.cross_cutting_notes)
    lines.extend(
        [
            "",
            "## All prototypes",
            "",
            "| Rank | Id | Height | Encoding | Keeps | Loses | Sparse levels | Greyscale | Precedent |",
            "|---|---|---|---|---|---|---|---|---|",
            *(_prototype_row(prototype, ranks.get(prototype.id)) for prototype in gallery.prototypes),
            "",
            "Precedents are from memory and were not checked against any paper, unless a row says otherwise.",
            "",
        ]
    )
    text = "\n".join(lines)
    raise_on_forbidden_terms(text, tables.config.sentences.forbidden_terms, f"{gallery.result_key} proposals.md")
    path = folder / "proposals.md"
    path.write_text(text, encoding="utf-8")
    return path
