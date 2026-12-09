"""Deliverable 1: grids. Columns = frames; rows = (scene, frame) label, input image, ground truth, DA3-GIANT, TinyViT, RepViT, FastViT, EfficientViT.
Reads results/ (see results/README.md).

  python deliverables/code/make_grids.py                       # 10 grids, one per scene, 20 frame columns  -> deliverables/1_grids/scene<ID>_grid.png
  python deliverables/code/make_grids.py --select 400:11 401:0 403:14 406:16 --tile 420 --name selected_grid
                                                               # one grid with hand-picked (scene:frame) columns -> deliverables/1_grids/selected_grid.png
  python deliverables/code/make_grids.py --select 400:11 401:0 403:14 406:16 --tile 420 --transpose --name selected_grid_transposed
                                                               # same pictures, rows = the selected frames, columns = image, ground truth, models
Row labels are drawn vertically (rotated) so they can be large; --label-side left|right, --label-font / --header-font set the sizes.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
ROWS = [("Image", "inputs", None), ("Ground truth", "gt", None), ("DA3-GIANT", "da3_giant", None),
        ("TinyViT", "tinyvit", None), ("RepViT", "repvit", None), ("FastViT", "fastvit", None),
        ("EfficientViT", "efficientvit", None)]


def tile_path(folder: str, prefix: str | None, scene: str, frame: int) -> Path:
    if folder == "inputs":
        return RES / "inputs" / f"{scene}_{frame}.jpg"
    return RES / folder / "depthmaps" / f"{scene}_{frame}.png"


def vertical_text(text: str, font, side: str, fill="black"):
    """Text rotated 90 deg (reads bottom-to-top on the left, top-to-bottom on the right) as an RGBA image."""
    l, t, r, b = font.getbbox(text)
    im = Image.new("RGBA", (r - l + 4, b - t + 4), (255, 255, 255, 0))
    ImageDraw.Draw(im).text((2 - l, 2 - t), text, fill=fill, font=font)
    return im.rotate(90 if side == "left" else -90, expand=True)


DEPTH_COLORS = np.array([[0xf3, 0xf9, 0xff], [0x9d, 0xc8, 0xf7], [0x33, 0x8c, 0xed], [0x17, 0x57, 0xac], [0x07, 0x1f, 0x42]], dtype=np.float64)


def depth_ranges() -> dict:
    """(scene, frame) -> (lo, hi) in meters: the range every depth tile of that frame is colored over (ground truth 2nd-98th percentile)."""
    path = RES / "gt" / "depth_range.csv"
    if not path.exists():
        return {}
    return {(r["scene"], int(r["frame"])): (float(r["lo_m"]), float(r["hi_m"])) for r in csv.DictReader(open(path))}


def gradient(length: int, thickness: int, vertical: bool) -> Image.Image:
    """The blue depth colormap as a bar: light (near, lo) to dark navy (far, hi). Vertical: hi on top, lo at the bottom. Horizontal: lo left, hi right."""
    t = np.linspace(1.0, 0.0, length) if vertical else np.linspace(0.0, 1.0, length)
    pos = t * (len(DEPTH_COLORS) - 1)
    i = np.minimum(pos.astype(int), len(DEPTH_COLORS) - 2)
    rgb = (DEPTH_COLORS[i] * (1 - (pos - i)[:, None]) + DEPTH_COLORS[i + 1] * (pos - i)[:, None]).round().astype(np.uint8)
    arr = np.repeat(rgb[:, None, :], thickness, axis=1) if vertical else np.repeat(rgb[None, :, :], thickness, axis=0)
    return Image.fromarray(arr)


T_NODES = np.linspace(0.0, 1.0, len(DEPTH_COLORS))
DEPTH_L = DEPTH_COLORS.sum(axis=1)                               # r+g+b falls strictly from the near end to the far end of the colormap -> invertible


def recolor(tile_img: Image.Image, lo: float, hi: float, new_lo: float, new_hi: float) -> Image.Image:
    """Re-color a depth tile that was colored over [lo, hi] meters so that it is colored over [new_lo, new_hi] instead.
    Colors are mapped back to depth through the colormap (8-bit accuracy; values clipped at lo / hi stay there); gray (invalid) pixels are kept."""
    a = np.asarray(tile_img.convert("RGB")).astype(np.float64)
    gray = (np.abs(a - 156.0) < 3).all(axis=2)
    t = np.interp(a.sum(axis=2), DEPTH_L[::-1], T_NODES[::-1])                  # 0 = near end, 1 = far end of the old range
    t2 = np.clip((lo + t * (hi - lo) - new_lo) / (new_hi - new_lo), 0.0, 1.0)
    out = np.stack([np.interp(t2, T_NODES, DEPTH_COLORS[:, c]) for c in range(3)], axis=2).round().astype(np.uint8)
    out[gray] = (0x9c, 0x9c, 0x9c)
    return Image.fromarray(out)


def get_tile(p: Path, folder: str, scene: str, frame: int, tile: int, ranges: dict, common):
    img = Image.open(p).convert("RGB").resize((tile, tile), Image.LANCZOS)
    if common and folder != "inputs" and (scene, frame) in ranges:
        img = recolor(img, *ranges[(scene, frame)], *common)
    return img


def scale_sizes(tile: int):
    return max(12, tile // 12), max(10, tile // 10)                 # tick font size, bar thickness


def nice_ticks(lo: float, hi: float, max_ticks: int = 5) -> list[float]:
    """Round tick values (0.25 / 0.5 / 1 / 2 / 5 m steps) inside [lo, hi], at most max_ticks of them."""
    for step in (0.25, 0.5, 1.0, 2.0, 5.0):
        first = np.ceil(lo / step - 1e-9) * step
        ticks = [round(float(v), 2) for v in np.arange(first, hi + 1e-9, step)]
        if len(ticks) <= max_ticks:
            return ticks
    return [lo, hi]


def tick_label(v: float) -> str:
    return f"{v:g} m"


def draw_vbar(canvas, d, x, y, h, lo, hi, font, bw, inset=0.0):
    """Vertical depth scale at (x, y), height h: far (hi) on top, near (lo) at the bottom, round tick values labeled in meters.
    inset = fraction of h left empty above and below the bar, so a bar sits clear of the neighbouring rows."""
    m = int(h * inset)
    y, h = y + m, h - 2 * m
    canvas.paste(gradient(h, bw, True), (x, y))
    d.rectangle([x, y, x + bw - 1, y + h - 1], outline="#444444")
    ticks = [(v, y + round((hi - v) / (hi - lo) * (h - 1))) for v in nice_ticks(lo, hi)]
    ticks = [(v, yy) for v, yy in ticks if yy - y > 1.3 * font.size] + [(hi, y)]      # the far end is labeled too; ticks that would collide with it are dropped
    for v, yy in ticks:
        d.line([x + bw - 1, yy, x + bw + 9, yy], fill="#222222", width=2)
        d.text((x + bw + 15, yy), tick_label(v if v != hi else round(hi, 1)), fill="black", font=font, anchor="lm")


def draw_hbar(canvas, d, x, y, w, lo, hi, font, bh, inset=0.0, max_ticks=3):
    """Horizontal depth scale at (x, y), width w: near (lo) on the left, far (hi) on the right, round tick values labeled underneath."""
    m = int(w * inset)
    x, w = x + m, w - 2 * m
    canvas.paste(gradient(w, bh, False), (x, y))
    d.rectangle([x, y, x + w - 1, y + bh - 1], outline="#444444")
    ticks = [(v, x + round((v - lo) / (hi - lo) * (w - 1)), "ma") for v in nice_ticks(lo, hi, max_ticks)]
    ticks = [t for t in ticks if x + w - 1 - t[1] > 4.6 * font.size] + [(hi, x + w - 1, "ra")]   # the far end is labeled too (right-aligned); ticks too close to it are dropped
    for v, xx, anchor in ticks:
        d.line([xx, y + bh - 1, xx, y + bh + 9], fill="#222222", width=2)
        d.text((xx, y + bh + 13), tick_label(v if v != hi else round(hi, 1)), fill="black", font=font, anchor=anchor)


def make_grid(columns: list[tuple[str, int]], out: Path, tile: int, side: str, label_font: int | None, header_font: int | None, common=None):
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    f_row = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), label_font or max(16, tile // 8))
    f_col = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), header_font or max(12, tile // 11))
    f_tick = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), scale_sizes(tile)[0])
    bh = scale_sizes(tile)[1]
    ranges = depth_ranges()
    pad = max(4, tile // 40)
    head = int(f_col.size * 2.2)
    left = int(f_row.size * 1.9)                       # one vertical text line + margins
    foot = pad * 3 + bh + int(f_tick.size * 2.6) if ranges else 0
    W, H = left + len(columns) * (tile + pad), head + len(ROWS) * (tile + pad) + foot
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    x0 = left if side == "left" else 0
    for c, (scene, frame) in enumerate(columns):
        x = x0 + c * (tile + pad)
        d.text((x + tile // 2, head // 2), f"({scene}, f{frame:02d})", fill="black", font=f_col, anchor="mm")
        for r, (label, folder, prefix) in enumerate(ROWS):
            y = head + r * (tile + pad)
            p = tile_path(folder, prefix, scene, frame)
            if p.exists():
                canvas.paste(get_tile(p, folder, scene, frame, tile, ranges, common), (x, y))
            else:
                d.rectangle([x, y, x + tile - 1, y + tile - 1], outline="#bbbbbb")
                d.text((x + tile // 2, y + tile // 2), "n/a", fill="#888888", font=f_col, anchor="mm")
        if not common and (scene, frame) in ranges:     # the scale of this frame's depth tiles, under the column
            draw_hbar(canvas, d, x, head + len(ROWS) * (tile + pad) + pad * 2, tile, *ranges[(scene, frame)], f_tick, bh, inset=0.08)
    if common:                                          # one shared scale under the whole grid
        draw_hbar(canvas, d, x0, head + len(ROWS) * (tile + pad) + pad * 2, len(columns) * (tile + pad) - pad, *common, f_tick, bh, max_ticks=5)
    for r, (label, _, _) in enumerate(ROWS):
        im = vertical_text(label, f_row, side)
        y = head + r * (tile + pad) + (tile - im.height) // 2
        x = (left - im.width) // 2 if side == "left" else x0 + len(columns) * (tile + pad) + (left - im.width) // 2
        canvas.paste(im, (x, y), im)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    print(f"wrote {out}  ({W}x{H})", flush=True)


def make_grid_transposed(items: list[tuple[str, int]], out: Path, tile: int, side: str, label_font: int | None, header_font: int | None, common=None):
    """Transposed layout: columns = Image, Ground truth, DA3-GIANT, ... ; rows = the (scene, frame) items. Row labels are vertical.
    A depth scale in meters sits at the right of each row (every depth tile of a row is colored over that frame's own range)."""
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    f_head = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), label_font or max(16, tile // 8))     # model names above the columns
    f_row = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), header_font or max(16, tile // 8))      # "(scene, fNN)" beside the rows
    f_tick = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), scale_sizes(tile)[0])
    bw = scale_sizes(tile)[1]
    ranges = depth_ranges()
    pad = max(4, tile // 40)
    head = int(f_head.size * 2.0)
    left = int(f_row.size * 1.9)
    bar_area = pad * 3 + bw + 15 + int(f_tick.size * 3.7) + pad * 2 if ranges else 0
    W, H = left + len(ROWS) * (tile + pad) + bar_area, head + len(items) * (tile + pad)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    x0 = left if side == "left" else 0
    for c, (label, folder, prefix) in enumerate(ROWS):
        x = x0 + c * (tile + pad)
        d.text((x + tile // 2, head // 2), label, fill="black", font=f_head, anchor="mm")
        for r, (scene, frame) in enumerate(items):
            y = head + r * (tile + pad)
            p = tile_path(folder, prefix, scene, frame)
            if p.exists():
                canvas.paste(get_tile(p, folder, scene, frame, tile, ranges, common), (x, y))
            else:
                d.rectangle([x, y, x + tile - 1, y + tile - 1], outline="#bbbbbb")
    for r, (scene, frame) in enumerate(items):
        y = head + r * (tile + pad)
        if not common and (scene, frame) in ranges:
            draw_vbar(canvas, d, x0 + len(ROWS) * (tile + pad) + pad * 3, y, tile, *ranges[(scene, frame)], f_tick, bw, inset=0.08)
        im = vertical_text(f"({scene}, f{frame:02d})", f_row, side)
        x = (left - im.width) // 2 if side == "left" else x0 + len(ROWS) * (tile + pad) + bar_area + (left - im.width) // 2
        canvas.paste(im, (x, y + (tile - im.height) // 2), im)
    if common:                                          # one shared scale at the right of the whole grid
        draw_vbar(canvas, d, x0 + len(ROWS) * (tile + pad) + pad * 3, head, len(items) * (tile + pad) - pad, *common, f_tick, bw)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    print(f"wrote {out}  ({W}x{H})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, default=192, help="pixel size of each image tile (source images are 700x700)")
    ap.add_argument("--scenes", nargs="+", default=[str(s) for s in range(400, 410)])
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--select", nargs="+", default=None, metavar="SCENE:FRAME", help="one grid with these columns, e.g. 400:11 401:0")
    ap.add_argument("--name", default="selected_grid", help="file name (without .png) for --select")
    ap.add_argument("--transpose", action="store_true", help="with --select: columns = image, ground truth, models; rows = the selected (scene, frame)")
    ap.add_argument("--label-side", choices=["left", "right"], default="left")
    ap.add_argument("--label-font", type=int, default=None)
    ap.add_argument("--header-font", type=int, default=None)
    ap.add_argument("--common-range", nargs="*", type=float, default=None, metavar="M",
                    help="color every frame over ONE depth range with a single scale bar: no value = from the shown frames, or LO HI in meters (e.g. 0.4 8). "
                         "Default: each frame uses its own range (ground truth 2nd-98th percentile) with a scale bar per frame")
    ap.add_argument("--exclude", nargs="+", default=[], metavar="FOLDER", help="leave these model columns out, by their results/ folder name, e.g. efficientvit")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "deliverables" / "1_grids")
    a = ap.parse_args()
    ROWS[:] = [r for r in ROWS if r[1] not in a.exclude]
    cols_all = [(s.split(":")[0], int(s.split(":")[1])) for s in a.select] if a.select else [(sc, c) for sc in a.scenes for c in range(a.frames)]
    common = None
    if a.common_range is not None:
        if len(a.common_range) == 2:
            common = tuple(a.common_range)
        elif not a.common_range:
            r = depth_ranges()
            common = (np.floor(min(r[c][0] for c in cols_all) * 10) / 10, np.ceil(max(r[c][1] for c in cols_all) * 10) / 10)
        else:
            raise SystemExit("--common-range takes no value or two (LO HI)")
        print(f"common depth range: {common[0]:.1f} - {common[1]:.1f} m", flush=True)
    if a.select:
        (make_grid_transposed if a.transpose else make_grid)(cols_all, a.out_dir / f"{a.name}.png", a.tile, a.label_side, a.label_font, a.header_font, common)
    else:
        for scene in a.scenes:
            make_grid([(scene, c) for c in range(a.frames)], a.out_dir / f"scene{scene}_grid.png", a.tile, a.label_side, a.label_font, a.header_font, common)


if __name__ == "__main__":
    main()
