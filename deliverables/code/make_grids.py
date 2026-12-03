"""Deliverable 1: one grid per scene (10 grids). Columns = the 20 frames; rows = (scene, frame) label, input image, ground truth,
DA3-GIANT, TinyViT, RepViT, FastViT. Reads results/ (see results/README.md); writes deliverables/1_grids/scene<ID>_grid.png.

  python deliverables/code/make_grids.py [--tile 192] [--scenes 400 401]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
ROWS = [("image", "inputs", None), ("ground truth", "gt", "gt"), ("DA3-GIANT", "da3_giant", "da3_giant"),
        ("TinyViT", "tinyvit", "tinyvit"), ("RepViT", "repvit", "repvit"), ("FastViT", "fastvit", "fastvit")]


def tile_path(folder: str, prefix: str | None, scene: str, frame: int) -> Path:
    if folder == "inputs":
        return RES / "inputs" / f"scene{scene}_frame{frame:02d}.png"
    return RES / folder / "vis" / f"{prefix}_scene{scene}_frame{frame:02d}.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, default=192, help="pixel size of each image tile (source images are 700x700)")
    ap.add_argument("--scenes", nargs="+", default=[str(s) for s in range(400, 410)])
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "deliverables" / "1_grids")
    a = ap.parse_args()
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    f_row = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), max(14, a.tile // 9))
    f_col = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), max(12, a.tile // 11))
    pad, left, head = 4, max(190, int(a.tile * 1.05)), max(34, a.tile // 5)
    W = left + a.frames * (a.tile + pad)
    H = head + len(ROWS) * (a.tile + pad)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for scene in a.scenes:
        canvas = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(canvas)
        for c in range(a.frames):
            x = left + c * (a.tile + pad)
            d.text((x + a.tile // 2, head // 2), f"({scene}, f{c:02d})", fill="black", font=f_col, anchor="mm")   # row 1: (scene #, frame #)
            for r, (label, folder, prefix) in enumerate(ROWS):
                y = head + r * (a.tile + pad)
                p = tile_path(folder, prefix, scene, c)
                if p.exists():
                    canvas.paste(Image.open(p).convert("RGB").resize((a.tile, a.tile), Image.LANCZOS), (x, y))
                else:
                    d.rectangle([x, y, x + a.tile - 1, y + a.tile - 1], outline="#bbbbbb")
                    d.text((x + a.tile // 2, y + a.tile // 2), "n/a", fill="#888888", font=f_col, anchor="mm")
                if c == 0:
                    d.text((left - 10, y + a.tile // 2), label, fill="black", font=f_row, anchor="rm")
        out = a.out_dir / f"scene{scene}_grid.png"
        canvas.save(out, optimize=True)
        print(f"wrote {out}  ({W}x{H})", flush=True)


if __name__ == "__main__":
    main()
