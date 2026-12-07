"""Approximate slide renderer for visual QA (no LibreOffice / PowerPoint automation needed)."""
from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Emu

FONT_DIR = Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts")
FONTS = {
    ("Calibri", False, False): "Calibri.ttf", ("Calibri", True, False): "Calibrib.ttf",
    ("Calibri", False, True): "Calibrii.ttf", ("Calibri", True, True): "Calibriz.ttf",
    ("Cambria", False, False): "Cambria.ttc", ("Cambria", True, False): "Cambriab.ttf",
    ("Cambria", False, True): "Cambriai.ttf", ("Cambria", True, True): "Cambriaz.ttf",
}
DPI = 110
_cache: dict = {}


def font(name: str, bold: bool, italic: bool, size_pt: float) -> ImageFont.FreeTypeFont:
    key = (name if name in ("Calibri", "Cambria") else "Calibri", bool(bold), bool(italic))
    px = max(1, int(round(size_pt * DPI / 72)))
    k = (key, px)
    if k not in _cache:
        _cache[k] = ImageFont.truetype(str(FONT_DIR / FONTS[key]), px)
    return _cache[k]


def px(emu: int) -> int:
    return int(round(Emu(emu).inches * DPI))


def rgb(c, default=(0, 0, 0)):
    try:
        return tuple(int(str(c.rgb)[i : i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def wrap(draw, text, f, width):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=f) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def draw_text_frame(draw, tf, x, y, w, h, problems, label):
    ml = px(tf.margin_left or Emu(91440))
    mr = px(tf.margin_right or Emu(91440))
    mt = px(tf.margin_top or Emu(45720))
    inner_w = w - ml - mr
    cy = y + mt
    blocks = []
    for p in tf.paragraphs:
        runs = p.runs
        if not runs:
            continue
        r = runs[0]
        size = (r.font.size or p.font.size or Emu(18 * 12700)).pt
        f = font(r.font.name or "Calibri", r.font.bold, r.font.italic, size)
        col = rgb(r.font.color) if r.font.color and r.font.color.type is not None else (0, 0, 0)
        text = "".join(x.text for x in runs)
        lines = wrap(draw, text, f, inner_w)
        lh = int(size * DPI / 72 * 1.2)
        after = int((p.space_after.pt if p.space_after is not None else 0) * DPI / 72)
        blocks.append((lines, f, col, lh, after, p.alignment))
    total = sum(len(b[0]) * b[3] + b[4] for b in blocks)
    if tf.vertical_anchor is not None and int(tf.vertical_anchor) == 3:  # middle
        cy = y + (h - total) // 2
    for lines, f, col, lh, after, align in blocks:
        for ln in lines:
            lx = x + ml
            if align is not None and int(align) == 2:  # center
                lx = x + (w - draw.textlength(ln, font=f)) // 2
            draw.text((lx, cy), ln, font=f, fill=col)
            if draw.textlength(ln, font=f) > inner_w + 2:
                problems.append(f"{label}: a word is wider than its box: '{ln[:40]}'")
            cy += lh
        cy += after
    used = cy - y
    if used > h + 4 and total > 0:
        problems.append(f"{label}: text needs {used / DPI:.2f}\" but box is {h / DPI:.2f}\" high")


def render(path: Path, out_dir: Path) -> list[str]:
    prs = Presentation(path)
    W, H = px(prs.slide_width), px(prs.slide_height)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for i, slide in enumerate(prs.slides, 1):
        bgc = (255, 255, 255)
        try:
            bgc = rgb(slide.background.fill.fore_color, bgc)
        except Exception:
            pass
        im = Image.new("RGB", (W, H), bgc)
        d = ImageDraw.Draw(im)
        for sh in slide.shapes:
            x, y, w, h = px(sh.left), px(sh.top), px(sh.width), px(sh.height)
            label = f"slide {i} '{sh.name}'"
            if x < 0 or y < 0 or x + w > W + 2 or y + h > H + 2:
                problems.append(f"{label}: outside the slide")
            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pic = Image.open(io.BytesIO(sh.image.blob)).convert("RGB").resize((max(w, 1), max(h, 1)))
                im.paste(pic, (x, y))
            elif sh.shape_type == MSO_SHAPE_TYPE.TABLE:
                tbl = sh.table
                cy = y
                for r in tbl.rows:
                    cx = x
                    rh = px(r.height)
                    for ci, cell in enumerate(r.cells):
                        cw = px(tbl.columns[ci].width)
                        fill = rgb(cell.fill.fore_color, (255, 255, 255)) if cell.fill.type is not None else (255, 255, 255)
                        d.rectangle([cx, cy, cx + cw, cy + rh], fill=fill, outline=(200, 200, 200))
                        draw_text_frame(d, cell.text_frame, cx, cy, cw, rh, problems, f"{label} cell")
                        cx += cw
                    cy += rh
            elif sh.shape_type == MSO_SHAPE_TYPE.LINE or sh.__class__.__name__ == "Connector":
                d.line([x, y, x + w, y + h] if not sh.begin_x > sh.end_x else [x + w, y, x, y + h], fill=(120, 120, 120), width=2)
            else:
                if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                    try:
                        fill = rgb(sh.fill.fore_color, None) if sh.fill.type == 1 else None
                    except Exception:
                        fill = None
                    if fill:
                        d.rounded_rectangle([x, y, x + w, y + h], radius=min(w, h) // 10, fill=fill)
                if sh.has_text_frame and sh.text_frame.text.strip():
                    draw_text_frame(d, sh.text_frame, x, y, w, h, problems, label)
        im.save(out_dir / f"slide-{i:02d}.png")
    return problems


if __name__ == "__main__":
    probs = render(Path(sys.argv[1]), Path(sys.argv[2]))
    for p in probs:
        print("PROBLEM", p)
    print(f"{len(probs)} problem(s)")
