"""Layout check for slides/hybrid_fund_recommender.pptx without a renderer.

    DECK_LOG=/tmp/deck_log.json PPTX_SKILL_DIR=... node slides/build_deck.js
    python scripts/check_deck_layout.py /tmp/deck_log.json

Measures every text box with the real Calibri/Cambria files and reports text that does not fit its
box, anything outside the slide, and text boxes that overlap each other. Run it after each rebuild.
"""
import json
import sys
from pathlib import Path

from PIL import ImageFont

FD = Path.home() / ".local/share/fonts/microsoft"
FILES = {("Calibri", False): "calibri.ttf", ("Calibri", True): "calibrib.ttf",
         ("Cambria", False): "cambria.ttc", ("Cambria", True): "cambriab.ttf"}
_cache = {}
W_IN, H_IN = 13.333, 7.5


def font(face, bold, size):
    key = (face, bool(bold), round(size * 4))
    if key not in _cache:
        _cache[key] = ImageFont.truetype(str(FD / FILES[(face if face in ("Calibri", "Cambria") else "Calibri", bool(bold))]), int(round(size * 4)))
    return _cache[key]


def width_pt(text, face, bold, size):
    return font(face, bold, size).getlength(text) / 4.0


def paragraphs(a, o):
    """-> list of paragraphs, each a list of (text, face, bold, size) runs, plus bullet flag and space-after."""
    face, size, bold = o.get("fontFace", "Calibri"), o.get("fontSize", 18), o.get("bold", False)
    if isinstance(a, str):
        return [([(a, face, bold, size)], False)]
    paras, cur, bullet = [], [], False
    for i, r in enumerate(a):
        ro = r.get("options", {})
        cur.append((r["text"], ro.get("fontFace", face), ro.get("bold", bold), ro.get("fontSize", size)))
        bullet = bullet or bool(ro.get("bullet"))
        if ro.get("breakLine") or i == len(a) - 1:
            paras.append((cur, bullet)); cur, bullet = [], False
    return paras


def height_pt(a, o, width):
    total = 0.0
    for runs, bullet in paragraphs(a, o):
        avail = width - (14 if bullet else 0)
        line_w, lines, size_max = 0.0, 1, max(r[3] for r in runs)
        for text, face, bold, size in runs:
            for k, word in enumerate(text.replace("\n", " ").split(" ")):
                w = width_pt(("" if (k == 0 and line_w == 0) else " ") + word, face, bold, size)
                if line_w + w > avail and line_w > 0:
                    lines += 1; line_w = width_pt(word, face, bold, size)
                else:
                    line_w += w
        total += lines * size_max * 1.2 + o.get("paraSpaceAfter", 0) * (1 if len(paragraphs(a, o)) > 1 else 0)
    return total


def main(log):
    ev = json.load(open(log))
    bad = 0
    boxes = {}
    for e in ev:
        if e["kind"] != "addText":
            continue
        e = {**e, "a": e["args"][0]}
        o = (e["args"][1] if len(e["args"]) > 1 else {}) or {}
        if o.get("placeholder") == "title":
            o = {**o, "x": 0.6, "y": 0.38, "w": W_IN - 1.2, "h": 0.85, "fontFace": "Cambria", "fontSize": 34, "bold": True}
        x, y, w, h = (o.get(k) for k in "xywh")
        if None in (x, y, w, h):
            continue
        mg = o.get("margin", 0.1) if o.get("margin") is not None else 0.1
        mg_pt = (mg if mg > 1 else mg * 72) if isinstance(mg, (int, float)) else 0
        need = height_pt(e["a"], o, w * 72 - 2 * mg_pt) + 2 * mg_pt
        have = h * 72
        label = (e["a"] if isinstance(e["a"], str) else "".join(r["text"] for r in e["a"]))[:48].replace("\n", " ")
        if need > have * 1.02:
            bad += 1; print(f"  OVERFLOW slide {e['slide']:>2}: needs {need / 72:.2f} in, box {h:.2f} in  \"{label}\"")
        if x < -0.01 or y < -0.01 or x + w > W_IN + 0.01 or y + h > H_IN + 0.01:
            bad += 1; print(f"  OFF-SLIDE slide {e['slide']:>2}: ({x:.2f},{y:.2f},{w:.2f},{h:.2f})  \"{label}\"")
        if o.get("fontSize") and o["fontSize"] < 10 and not isinstance(e["a"], list):
            bad += 1; print(f"  TINY slide {e['slide']}: {o['fontSize']}pt \"{label}\"")
        boxes.setdefault(e["slide"], []).append((x, y, x + w, y + min(h, need / 72), label, o.get("valign")))
    for sl, bs in boxes.items():
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                ox, oy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                if ox > 0.05 and oy > 0.05:
                    bad += 1; print(f"  OVERLAP slide {sl:>2}: \"{a[4]}\" x \"{b[4]}\"  ({ox:.2f} x {oy:.2f} in)")
    print("layout check:", "no problems found" if not bad else f"{bad} problem(s)")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
