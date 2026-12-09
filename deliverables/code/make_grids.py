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
from pathlib import Path

import matplotlib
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


def make_grid(columns: list[tuple[str, int]], out: Path, tile: int, side: str, label_font: int | None, header_font: int | None):
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    f_row = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), label_font or max(16, tile // 8))
    f_col = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), header_font or max(12, tile // 11))
    pad = max(4, tile // 40)
    head = int(f_col.size * 2.2)
    left = int(f_row.size * 1.9)                       # one vertical text line + margins
    W, H = left + len(columns) * (tile + pad), head + len(ROWS) * (tile + pad)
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
                canvas.paste(Image.open(p).convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y))
            else:
                d.rectangle([x, y, x + tile - 1, y + tile - 1], outline="#bbbbbb")
                d.text((x + tile // 2, y + tile // 2), "n/a", fill="#888888", font=f_col, anchor="mm")
    for r, (label, _, _) in enumerate(ROWS):
        im = vertical_text(label, f_row, side)
        y = head + r * (tile + pad) + (tile - im.height) // 2
        x = (left - im.width) // 2 if side == "left" else x0 + len(columns) * (tile + pad) + (left - im.width) // 2
        canvas.paste(im, (x, y), im)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    print(f"wrote {out}  ({W}x{H})", flush=True)


def make_grid_transposed(items: list[tuple[str, int]], out: Path, tile: int, side: str, label_font: int | None, header_font: int | None):
    """Transposed layout: columns = Image, Ground truth, DA3-GIANT, ... ; rows = the (scene, frame) items. Row labels are vertical."""
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    f_head = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), label_font or max(16, tile // 8))     # model names above the columns
    f_row = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), header_font or max(16, tile // 8))      # "(scene, fNN)" beside the rows
    pad = max(4, tile // 40)
    head = int(f_head.size * 2.0)
    left = int(f_row.size * 1.9)
    W, H = left + len(ROWS) * (tile + pad), head + len(items) * (tile + pad)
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
                canvas.paste(Image.open(p).convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y))
            else:
                d.rectangle([x, y, x + tile - 1, y + tile - 1], outline="#bbbbbb")
    for r, (scene, frame) in enumerate(items):
        im = vertical_text(f"({scene}, f{frame:02d})", f_row, side)
        y = head + r * (tile + pad) + (tile - im.height) // 2
        x = (left - im.width) // 2 if side == "left" else x0 + len(ROWS) * (tile + pad) + (left - im.width) // 2
        canvas.paste(im, (x, y), im)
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
    ap.add_argument("--out-dir", type=Path, default=ROOT / "deliverables" / "1_grids")
    a = ap.parse_args()
    if a.select:
        cols = [(s.split(":")[0], int(s.split(":")[1])) for s in a.select]
        (make_grid_transposed if a.transpose else make_grid)(cols, a.out_dir / f"{a.name}.png", a.tile, a.label_side, a.label_font, a.header_font)
    else:
        for scene in a.scenes:
            make_grid([(scene, c) for c in range(a.frames)], a.out_dir / f"scene{scene}_grid.png", a.tile, a.label_side, a.label_font, a.header_font)


if __name__ == "__main__":
    main()
