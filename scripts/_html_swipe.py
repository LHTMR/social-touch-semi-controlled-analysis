"""Swipe comparison for heatmaps that share one XY + colour space, as a self-contained HTML block.

The images of two or more variants are stacked exactly on top of each other. A vertical line splits the view: left of it the variant chosen as
"left" is shown, right of it the variant chosen as "right". The line is dragged with mouse or touch (pointer events) or moved with a range slider
placed above the image (arrow keys work on it). With more than two variants two selectors above the image choose which variant is left and which is right.

Alignment is the caller's duty and is enforced as far as it can be checked:
  * every image of one block must have the same pixel width and height (read from the PNG header; otherwise ValueError);
  * figures are made with `new_map_figure` (fixed figure size, fixed axes rectangle, no layout engine) and written with `png_b64`
    (no bbox_inches="tight"; a figure with a layout engine is refused), so equal axis limits give equal pixel positions.

Use: put `swipe_head()` once into <head>; put `swipe_block(...)` wherever a swipe belongs. No external file, no CDN.
"""
from __future__ import annotations

import base64
import html
import io
import struct
from typing import Mapping

from matplotlib.figure import Figure

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FIG_SIZE = (6.6, 5.0)                       # inches; with dpi 100 -> 660 x 500 px, identical for every image
AX_RECT = (0.105, 0.105, 0.70, 0.80)        # [left, bottom, width, height] of the map axes, figure fractions
AX_RECT_NO_CBAR = (0.105, 0.105, 0.87, 0.80)
CAX_RECT = (0.845, 0.105, 0.028, 0.80)      # colour bar axes


# ------------------------------------------------------------------ figures
def new_map_figure(with_colorbar: bool, figsize: tuple[float, float] = FIG_SIZE):
    """Return (fig, ax, cax); cax is None without colour bar. The rectangles are fixed, nothing is adjusted afterwards."""
    fig = Figure(figsize=figsize)
    ax = fig.add_axes(AX_RECT if with_colorbar else AX_RECT_NO_CBAR)
    cax = fig.add_axes(CAX_RECT) if with_colorbar else None
    return fig, ax, cax


def corner_label(ax, text: str) -> None:
    """Variant name in the upper-left corner of the axes, so the swiped side can be told apart."""
    ax.text(0.015, 0.985, text, transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold", zorder=20,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#444444", "pad": 2.5})


def png_b64(fig: Figure, dpi: int = 100) -> str:
    """Base64 PNG of the figure exactly as laid out (no bbox_inches='tight', no layout engine)."""
    if fig.get_layout_engine() is not None:
        raise ValueError("a figure for a swipe must not use a layout engine (tight_layout / constrained): pixel positions would differ between variants")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def png_size(b64: str) -> tuple[int, int]:
    """(width, height) in pixels from the PNG header of a base64 PNG."""
    head = base64.b64decode(b64[:48] + "=" * (-len(b64[:48]) % 4))[:24]
    if len(head) < 24 or head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        raise ValueError("not a PNG image")
    return struct.unpack(">II", head[16:24])


# ------------------------------------------------------------------ html
CSS = """
.swipe{margin:14px 0;width:100%}
.swipe-ctl{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;font-size:.85rem;margin-bottom:4px}
.swipe-ctl select{font:inherit}
.swipe-range{flex:1 1 100%;width:100%;margin:2px 0;cursor:ew-resize}
.swipe-box{position:relative;width:100%;overflow:hidden;border:1px solid var(--line,#ccc);background:#fff;touch-action:pan-y;user-select:none;-webkit-user-select:none;cursor:ew-resize}
.swipe-box img{position:absolute;left:0;top:0;width:100%;height:100%;max-width:none;border:0;pointer-events:none;display:none}
.swipe-line{position:absolute;top:0;bottom:0;width:0;border-left:2px solid #111;box-shadow:0 0 0 1px #fff;pointer-events:none;z-index:5}
.swipe-handle{position:absolute;top:50%;left:-14px;width:28px;height:28px;margin-top:-14px;border-radius:50%;background:#fff;border:2px solid #111;box-sizing:border-box;text-align:center;font:700 13px/24px system-ui,sans-serif;color:#111}
.swipe-cap{font-size:.9rem;color:var(--mut,#555)}
.swipe-now{font-weight:600}
"""

JS = """
(function(){
function init(fig){
  var box=fig.querySelector('.swipe-box'), rng=fig.querySelector('.swipe-range'), line=fig.querySelector('.swipe-line');
  var imgs=Array.prototype.slice.call(box.querySelectorAll('img')), now=fig.querySelector('.swipe-now');
  var selL=fig.querySelector('.swipe-l'), selR=fig.querySelector('.swipe-r');
  if(!box||!rng||!line||!now||imgs.length<2) throw new Error('swipe block is incomplete');
  var left=fig.getAttribute('data-left'), right=fig.getAttribute('data-right');
  function draw(){
    var p=parseFloat(rng.value);
    if(!isFinite(p)) throw new Error('swipe position is not a number');
    imgs.forEach(function(im){
      var v=im.getAttribute('data-v');
      if(v===left){im.style.display='block';im.style.zIndex=2;im.style.clipPath='inset(0 '+(100-p)+'% 0 0)';}
      else if(v===right){im.style.display='block';im.style.zIndex=1;im.style.clipPath='none';}
      else{im.style.display='none';}
    });
    line.style.left=p+'%';
    now.textContent='Left of the line: '+left+'. Right of the line: '+right+'.';
  }
  function fromEvent(e){
    var r=box.getBoundingClientRect();
    rng.value=Math.max(0,Math.min(100,100*(e.clientX-r.left)/r.width));
    draw();
  }
  var down=false;
  box.addEventListener('pointerdown',function(e){down=true;box.setPointerCapture(e.pointerId);fromEvent(e);});
  box.addEventListener('pointermove',function(e){if(down)fromEvent(e);});
  box.addEventListener('pointerup',function(e){down=false;box.releasePointerCapture(e.pointerId);});
  box.addEventListener('pointercancel',function(){down=false;});
  rng.addEventListener('input',draw);
  if(selL){selL.value=left;selL.addEventListener('change',function(){left=selL.value;draw();});}
  if(selR){selR.value=right;selR.addEventListener('change',function(){right=selR.value;draw();});}
  draw();
}
function all(){Array.prototype.forEach.call(document.querySelectorAll('figure.swipe'),init);}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',all);else all();
})();
"""


def swipe_head() -> str:
    """CSS and JS of the swipe blocks; emit once per page, inside <head>."""
    return f"<style id='swipe-css'>{CSS}</style><script id='swipe-js'>{JS}</script>"


def swipe_block(images: Mapping[str, str], left: str, right: str, caption: str, alt: str) -> str:
    """HTML of one swipe. `images`: ordered {variant label: base64 PNG}; `left`/`right`: labels shown at the start; `caption` is plain text (escaped here)."""
    if len(images) < 2:
        raise ValueError(f"a swipe needs at least 2 variants, got {len(images)}")
    if left not in images or right not in images:
        raise ValueError(f"default pair ({left!r}, {right!r}) is not among the variants {list(images)}")
    if left == right:
        raise ValueError("left and right default must be different variants")
    sizes = {k: png_size(v) for k, v in images.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"images of one swipe differ in pixel size: {sizes}")
    w, h = next(iter(sizes.values()))
    e = html.escape
    sel = ""
    if len(images) > 2:
        opts = lambda cur: "".join(f"<option value='{e(k, quote=True)}'{' selected' if k == cur else ''}>{e(k)}</option>" for k in images)  # noqa: E731
        sel = (f"<label>left of the line: <select class='swipe-l' aria-label='variant shown left of the line'>{opts(left)}</select></label>"
               f"<label>right of the line: <select class='swipe-r' aria-label='variant shown right of the line'>{opts(right)}</select></label>")
    imgs = "".join(f"<img data-v='{e(k, quote=True)}' alt='{e(alt + ' - ' + k, quote=True)}' src='data:image/png;base64,{v}'>" for k, v in images.items())
    return (f"<figure class='swipe' style='max-width:{w}px' data-left='{e(left, quote=True)}' data-right='{e(right, quote=True)}'>"
            f"<div class='swipe-ctl'>{sel}<input class='swipe-range' type='range' min='0' max='100' step='0.1' value='50' aria-label='position of the dividing line'></div>"
            f"<div class='swipe-box' style='aspect-ratio:{w}/{h};max-width:{w}px'>{imgs}<div class='swipe-line'><div class='swipe-handle'>&harr;</div></div></div>"
            f"<figcaption class='swipe-cap'>{e(caption)} <span class='swipe-now'>Left of the line: {e(left)}. Right of the line: {e(right)}.</span> "
            "Drag the line, use the slider above the image (arrow keys work), or tap a position.</figcaption></figure>")
