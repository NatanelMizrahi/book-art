#!/usr/bin/env python3
"""
Book Art Folding Template Generator

Usage:
    python3 book_art.py --text "Passion" --font "Times New Roman" \
                        --height 21 --width 14 --pages 300 --output out

Produces:
    out_guide.pdf    — printable A4 folding guide strips (no page numbers)
    out_preview.gif  — animated fold simulation
"""

import argparse
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import binary_dilation, binary_erosion
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas


# ---------------------------------------------------------------------------
# 1.  Render text → high-res bitmap
# ---------------------------------------------------------------------------

OVERSAMPLE = 8   # pixel columns rendered per book page → smoother sampling

def render_text_bitmap(text: str, font_path: str | None, num_pages: int, height_px: int) -> np.ndarray:
    """
    Returns bool array (height_px × num_pages*OVERSAMPLE).
    Rendered at 4× height and OVERSAMPLE× width for quality, then:
      - vertically cropped to actual ink bounds (no font-metric padding)
      - resized to (height_px, num_pages*OVERSAMPLE)
    """
    W = num_pages * OVERSAMPLE
    H = height_px * 4

    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)

    font = None
    if font_path:
        try:
            for size in range(H, 4, -4):
                try:
                    font = ImageFont.truetype(font_path, size)
                except OSError:
                    continue
                bbox = draw.textbbox((0, 0), text, font=font)
                if bbox[2] - bbox[0] <= W * 0.97:
                    break
        except Exception:
            font = None
    if font is None:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((W - tw) // 2 - bbox[0], (H - th) // 2 - bbox[1]), text, fill=255, font=font)

    arr = np.array(img) > 64

    # Crop vertically to ink extent
    rows = np.where(arr.any(axis=1))[0]
    if len(rows):
        arr = arr[rows[0]:rows[-1] + 1, :]

    # Remove fully-empty columns (inter-letter gaps) so pages aren't wasted on spaces
    arr = arr[:, arr.any(axis=0)]

    final = Image.fromarray(arr.astype(np.uint8) * 255).resize((W, height_px), Image.LANCZOS)
    return np.array(final) > 64


# ---------------------------------------------------------------------------
# 2.  Bitmap → one fold per page, strictly alternating dot / line
# ---------------------------------------------------------------------------

def _ink_runs(col_mask: np.ndarray) -> list[tuple[int, int]]:
    """Return list of (start_row, end_row_exclusive) for each contiguous True run."""
    runs = []
    in_run = False
    start = 0
    H = len(col_mask)
    for r in range(H + 1):
        v = col_mask[r] if r < H else False
        if v and not in_run:
            start, in_run = r, True
        elif not v and in_run:
            runs.append((start, r))
            in_run = False
    return runs


DOT_THRESHOLD  = 0.005   # run height < 4 % of page height → dot, else line
MERGE_GAP_FRAC = 0.02   # only merge truly adjacent runs (s-crossing ~1%); 0.08 over-merged a/o counters
                         # (merges tight crossings like 's'/'z' while preserving
                         #  the larger counters of 'o', 'a', 'P', etc.)
MAX_RUNS       = 2       # after merging, keep at most this many (largest) runs


def bitmap_to_folds(bitmap: np.ndarray, num_pages: int) -> list[dict | None]:
    """
    One fold per page, type determined by chosen run height.

    For columns with multiple ink runs (counters, crossbars, serifs):
      1. Merge adjacent runs whose gap < MERGE_GAP_FRAC (absorbs thin crossbars
         and serifs that would otherwise create spurious extra bands).
      2. If still more than MAX_RUNS remain, keep only the two largest by span
         (the dominant strokes) and discard the rest.
      3. Toggle selects topmost / bottommost of the remaining 1-2 runs so that
         letter counters ('o', 'a', 'P' bowl …) stay visible as gaps.
    """
    H, W = bitmap.shape
    assert W == num_pages * OVERSAMPLE

    folds: list[dict | None] = []

    for p in range(num_pages):
        col_mask = bitmap[:, p * OVERSAMPLE : (p + 1) * OVERSAMPLE].any(axis=1)
        runs = _ink_runs(col_mask)

        if not runs:
            folds.append(None)
            continue

        # 1. Merge runs separated by a thin gap
        merged = [runs[0]]
        for r in runs[1:]:
            gap = (r[0] - merged[-1][1]) / H
            if gap < MERGE_GAP_FRAC:
                merged[-1] = (merged[-1][0], r[1])
            else:
                merged.append(r)

        # 2. For 4+ merged runs keep only 3: topmost, most-central, bottommost.
        if len(merged) > 3:
            top = merged[0]
            bot = merged[-1]
            mean_c = sum((r[0] + r[1]) / 2 for r in merged) / len(merged)
            mid = min(merged[1:-1], key=lambda r: abs((r[0] + r[1]) / 2 - mean_c))
            merged = sorted({top, mid, bot}, key=lambda r: r[0])

        # 3. Round-robin through all runs so every line is visible.
        #    1 run  → always that run
        #    2 runs → alternates top / bottom   (p%2)
        #    3 runs → cycles top / mid / bottom (p%3)
        r = merged[p % len(merged)]

        span = (r[1] - r[0]) / H
        kind = 'dot' if span < DOT_THRESHOLD else 'line'
        folds.append({'type': kind, 'top': r[0] / H, 'bottom': r[1] / H})

    return folds


# ---------------------------------------------------------------------------
# 3.  PDF guide
# ---------------------------------------------------------------------------
# Each strip = one book page.
# Marks are bare-minimum: a plain thin vertical line, or a small filled circle.
# No ticks, no separators. Strips are packed with a tiny gap between them.
# Strip HEIGHT = book height in mm so you can place the printed strip directly
# against the page edge and the marks align with the real fold positions.

STRIP_GAP_MM = 1.0    # gap between adjacent strips
LINE_LW_MM   = 0.80   # line stroke weight (fold mark)
DOT_R_MM     = 0.40   # dot radius
MARGIN_MM    = 5.0    # uniform margin on all sides


def build_pdf(folds: list[dict | None], book_h_cm: float, out_path: str):
    a4_w, a4_h = A4
    page_w_mm = a4_w / mm
    page_h_mm = a4_h / mm

    strip_h_mm = book_h_cm * 10          # exact book height → marks align 1:1
    strip_h_mm = min(strip_h_mm, page_h_mm - 2 * MARGIN_MM)

    # y baseline: centre the strip vertically on the A4 sheet
    yb_mm = (page_h_mm - strip_h_mm) / 2

    usable_w_mm = page_w_mm - 2 * MARGIN_MM

    # Auto-size strip width to pack all pages onto as few sheets as possible,
    # keeping each strip at least LINE_LW_MM wide + the gap.
    # Target: fit in 4 sheets max, min strip width = 1.0 mm.
    for target_sheets in range(1, 20):
        spp = math.ceil(len(folds) / target_sheets)     # strips per sheet
        strip_w_mm = usable_w_mm / spp - STRIP_GAP_MM
        if strip_w_mm >= 1.0:
            break

    n      = len(folds)
    sheets = math.ceil(n / spp)

    c = rl_canvas.Canvas(out_path, pagesize=A4)

    for sheet in range(sheets):
        for slot in range(spp):
            idx = sheet * spp + slot
            if idx >= n:
                break

            fold = folds[idx]
            if fold is None:
                continue

            # x centre of this strip
            cx = MARGIN_MM + (slot + 0.5) * (strip_w_mm + STRIP_GAP_MM)

            # Convert 0-1 fractions (top=0) → PDF y coords (bottom=0)
            ty  = yb_mm + (1.0 - fold['top'])    * strip_h_mm
            by_ = yb_mm + (1.0 - fold['bottom']) * strip_h_mm
            mid = (ty + by_) / 2

            # Faint grey guide line — full strip height for alignment
            c.setStrokeColorRGB(0.75, 0.75, 0.75)
            c.setLineWidth(0.10 * mm)
            c.line(cx * mm, yb_mm * mm, cx * mm, (yb_mm + strip_h_mm) * mm)

            c.setFillColorRGB(0, 0, 0)
            c.setStrokeColorRGB(0, 0, 0)

            if fold['type'] == 'dot':
                c.circle(cx * mm, mid * mm, DOT_R_MM * mm, fill=1, stroke=0)
            else:
                c.setLineWidth(LINE_LW_MM)
                c.line(cx * mm, ty * mm, cx * mm, by_ * mm)

        c.showPage()

    c.save()
    print(f"PDF → {out_path}  ({sheets} sheets, {spp} strips/sheet, "
          f"strip {strip_w_mm:.1f}mm wide × {strip_h_mm:.0f}mm tall)")


# ---------------------------------------------------------------------------
# 4.  PNG preview — B&W front-view of the finished book
# ---------------------------------------------------------------------------
# Grayscale model:
#   255 = white  (unfolded flat page, fully lit)
#   ~30 = black  (deep crease shadow)
# A fold is a bent page: one face tilts toward the viewer (stays bright),
# and the crease line at the fold edge throws a hard shadow.

def _lerpg(a: int, b: int, t: float) -> int:
    return int(a + (b - a) * max(0.0, min(1.0, t)))


def build_png(folds: list[dict | None], book_h_cm: float, book_w_cm: float, out_path: str):
    n = len(folds)

    IMG_H   = 900
    PAD     = 60
    book_px_h = IMG_H - PAD
    page_w  = max(2, min(8, 2400 // n))
    img_w   = page_w * n + PAD
    img_h   = IMG_H

    book_top  = PAD // 2
    book_bot  = book_top + book_px_h
    book_left = PAD // 2
    ph = book_bot - book_top

    # Dark canvas, medium-gray pages, white fold faces → strong contrast
    CANVAS =  18   # near-black border
    FLAT   = 195   # unfolded page (medium gray) — letters will be brighter
    BRIGHT = 255   # lit fold face (pure white)
    SHADOW =  12   # fold crease (near-black)

    img  = Image.new("L", (img_w, img_h), CANVAS)
    draw = ImageDraw.Draw(img)

    # Book block — clean flat gray
    draw.rectangle([book_left, book_top, book_left + img_w - PAD, book_bot], fill=FLAT)

    # Edge shadow drawn FIRST so fold rendering paints over it inside letters
    for dy in range(14):
        t = 1.0 - dy / 14
        shade = _lerpg(FLAT, CANVAS, t * 0.65)
        draw.line([(book_left, book_top + dy), (book_left + img_w - PAD, book_top + dy)], fill=shade)
        draw.line([(book_left, book_bot - dy), (book_left + img_w - PAD, book_bot - dy)], fill=shade)

    for i, fold in enumerate(folds):
        px = book_left + i * page_w

        if fold is not None:
            ty   = book_top + int(fold['top']    * ph)
            by_  = book_top + int(fold['bottom'] * ph)
            mid  = (ty + by_) // 2
            span = max(1, by_ - ty)

            if fold['type'] == 'dot':
                # Dot: bright at outer edges, dark at centre crease
                for dy in range(ty, by_ + 1):
                    t = max(0.0, abs(dy - mid) / max(1, span / 2))
                    draw.line([(px, dy), (px + page_w - 1, dy)],
                              fill=_lerpg(SHADOW, BRIGHT, t))
            else:
                # Line: hard shadow at top/bottom crease, white face
                crease = max(1, int(span * 0.07))
                for dy in range(ty, by_ + 1):
                    edge = min(dy - ty, by_ - dy)
                    t = min(1.0, edge / crease)
                    draw.line([(px, dy), (px + page_w - 1, dy)],
                              fill=_lerpg(SHADOW, BRIGHT, t))

    # Slight softening to smooth the pixel-level rendering
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))

    img.save(out_path)
    print(f"PNG → {out_path}  ({img_w}×{img_h} px, B&W)")


# ---------------------------------------------------------------------------
# 5.  Image bitmap loader (alternative to text rendering)
# ---------------------------------------------------------------------------

def load_image_bitmap(path: str, num_pages: int, height_px: int) -> np.ndarray:
    """
    Load an arbitrary B&W PNG and convert it to the same (height_px, num_pages*OVERSAMPLE)
    boolean array that render_text_bitmap produces.
    White = background, dark = ink.
    """
    raw = Image.open(path)
    if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
        bg = Image.new("RGBA", raw.size, (255, 255, 255, 255))
        bg.paste(raw.convert("RGBA"), mask=raw.convert("RGBA").split()[3])
        img = bg.convert("L")
    else:
        img = raw.convert("L")

    # Crop to ink bounding box (remove whitespace borders)
    arr = np.array(img)
    ink = arr < 128          # dark pixels = ink
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    if len(rows) and len(cols):
        arr = arr[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
        ink = ink[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]

    # If image is mostly filled (>50% ink), invert so white regions become ink.
    # Filled silhouettes have no per-column variation; the white negative space
    # (e.g. heart interior, flame gaps) carries the interesting structure.
    if ink.mean() > 0.5:
        arr = 255 - arr  # invert: white → dark (ink), black → white

    W = num_pages * OVERSAMPLE
    cropped = Image.fromarray(arr)
    final = cropped.resize((W, height_px), Image.LANCZOS)
    return np.array(final) < 128


# ---------------------------------------------------------------------------
# 6.  Font resolution helper
# ---------------------------------------------------------------------------

FONT_DIRS = [
    "/Library/Fonts",
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    os.path.expanduser("~/Library/Fonts"),
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "C:/Windows/Fonts",
]


def resolve_font(name: str) -> str | None:
    if os.path.isfile(name):
        return name
    for d in FONT_DIRS:
        for ext in ("", ".ttf", ".otf", ".TTF", ".OTF"):
            p = os.path.join(d, name + ext)
            if os.path.isfile(p):
                return p
    name_lower = name.lower()
    candidates = []
    for d in FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                fl = f.lower()
                if name_lower not in fl or not fl.endswith((".ttf", ".otf")):
                    continue
                stem = os.path.splitext(fl)[0].replace(name_lower, "")
                penalty = sum(1 for m in ("bold","italic","oblique","black","heavy",
                                          "light","thin","condensed","narrow","wide")
                              if m in stem)
                candidates.append((penalty, os.path.join(root, f)))
    if candidates:
        candidates.sort()
        return candidates[0][1]
    return None


# ---------------------------------------------------------------------------
# 6.  Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text",   default=None, help="Word/sentence to render")
    parser.add_argument("--image",  default=None, help="Path to a B&W PNG to use instead of text")
    parser.add_argument("--font",   default="Arial")
    parser.add_argument("--bold",   action="store_true", help="Use bold variant of the font")
    parser.add_argument("--height", type=float, default=21.0, help="Book height cm")
    parser.add_argument("--width",  type=float, default=14.0, help="Book width cm")
    parser.add_argument("--pages",  type=int,   default=300)
    parser.add_argument("--output", default="book_art")
    args = parser.parse_args()

    if not args.text and not args.image:
        parser.error("Provide --text or --image")

    HEIGHT_PX = 400

    if args.image:
        print(f"Loading image: {args.image}")
        bitmap = load_image_bitmap(args.image, args.pages, HEIGHT_PX)
    else:
        font_name = (args.font + " Bold") if args.bold else args.font
        font_path = resolve_font(font_name)
        if not font_path and args.bold:          # fall back to regular
            font_path = resolve_font(args.font)
        print(f"Font: {font_path or '(PIL default)'}")
        print(f"Rendering '{args.text}' ({args.pages} pages × {OVERSAMPLE}× oversample)…")
        bitmap = render_text_bitmap(args.text, font_path, args.pages, HEIGHT_PX)
    print(f"Ink coverage: {bitmap.sum()/bitmap.size*100:.1f}%")
    print("Computing folds…")
    folds = bitmap_to_folds(bitmap, args.pages)
    ink_pages = sum(1 for f in folds if f)
    dot_pages  = sum(1 for f in folds if f and f['type'] == 'dot')
    line_pages = sum(1 for f in folds if f and f['type'] == 'line')
    print(f"  {ink_pages} pages with folds: {dot_pages} dots, {line_pages} lines")

    pdf_path = args.output + "_guide.pdf"
    png_path = args.output + "_preview.png"

    print("Building PDF…")
    build_pdf(folds, args.height, pdf_path)

    print("Building preview PNG…")
    build_png(folds, args.height, args.width, png_path)

    print(f"\nDone!\n  {pdf_path}\n  {png_path}")


if __name__ == "__main__":
    main()
