"""Approximate PNG preview of each slide from the layout log (no PowerPoint/LibreOffice needed).

    DECK_LOG=/tmp/deck_log.json ... node slides/build_deck.js
    python scripts/render_deck_preview.py /tmp/deck_log.json /tmp/deck_preview

Draws shapes, images, text (real Calibri/Cambria metrics) and simplified bar/line charts. It is a
layout proxy for catching overlaps, crowding and contrast; chart styling in PowerPoint will differ a little.
"""
import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PX = 100.0                      # pixels per inch
FD = Path.home() / ".local/share/fonts/microsoft"
FONTS = {("Calibri", False): "calibri.ttf", ("Calibri", True): "calibrib.ttf", ("Cambria", False): "cambria.ttc", ("Cambria", True): "cambriab.ttf"}
BG = {"LIGHT": "#F6F8F7", "DARK": "#0B3C49"}
_f = {}


def font(face, bold, pt):
    k = (face, bool(bold), round(pt * 2))
    if k not in _f:
        _f[k] = ImageFont.truetype(str(FD / FONTS[(face if face in ("Calibri", "Cambria") else "Calibri", bool(bold))]), max(int(round(pt * PX / 72)), 6))
    return _f[k]


def hexc(c, default="#000000"):
    if isinstance(c, dict):
        c = c.get("color")
    return "#" + c if isinstance(c, str) and len(c) == 6 and not c.startswith("#") else default


def draw_text(d, a, o, master):
    face, size, bold = o.get("fontFace", "Calibri"), o.get("fontSize", 18), o.get("bold", False)
    color = o.get("color")
    if o.get("placeholder") == "title":
        o = {**o, "x": 0.6, "y": 0.38, "w": 12.133, "h": 0.85, "fontFace": "Cambria", "fontSize": 34, "bold": True, "valign": "top"}
        face, size, bold = "Cambria", 34, True
        color = "FFFFFF" if master == "DARK" else "0B3C49"
    x, y, w, h = (o[k] * PX for k in "xywh")
    mg = o.get("margin", 0.1)
    mg = (mg if mg > 1 else mg * 72) * PX / 72 if mg is not None else 0
    runs = [{"text": a, "options": {}}] if isinstance(a, str) else a
    paras, cur = [], []
    for i, r in enumerate(runs):
        cur.append(r)
        if r.get("options", {}).get("breakLine") or i == len(runs) - 1:
            paras.append(cur); cur = []
    lines = []                  # (list of (word, font, color), bullet, space_after_px, line_height)
    for p in paras:
        bullet = any(r.get("options", {}).get("bullet") for r in p)
        avail = w - 2 * mg - (14 * PX / 72 if bullet else 0)
        line, lw, first = [], 0.0, True
        lh = max(r.get("options", {}).get("fontSize", size) for r in p) * 1.2 * PX / 72
        for r in p:
            ro = r.get("options", {})
            fnt = font(ro.get("fontFace", face), ro.get("bold", bold), ro.get("fontSize", size))
            col = hexc(ro.get("color", color), "#1E2D33")
            for word in r["text"].replace("\n", " ").split(" "):
                ww = fnt.getlength(("" if not line else " ") + word)
                if lw + ww > avail and line:
                    lines.append((line, bullet and first, 0, lh, ro.get("align", o.get("align", "left")))); first = False; line, lw = [], 0.0
                    ww = fnt.getlength(word)
                line.append((("" if not line else " ") + word, fnt, col)); lw += ww
        lines.append((line, bullet and first, o.get("paraSpaceAfter", 0) * PX / 72, lh, o.get("align", "left")))
    total = sum(l[3] + l[2] for l in lines)
    top = y + mg
    if o.get("valign") == "middle":
        top = y + (h - total) / 2
    elif o.get("valign") == "bottom":
        top = y + h - total - mg
    cy = top
    for segs, bullet, after, lh, align in lines:
        wline = sum(f.getlength(t) for t, f, _ in segs)
        cx = x + mg + (14 * PX / 72 if bullet is not None and any(True for _ in [0]) and False else 0)
        indent = 14 * PX / 72 if any(r.get("options", {}).get("bullet") for r in runs) else 0
        if align == "center":
            cx = x + (w - wline) / 2
        elif align == "right":
            cx = x + w - mg - wline
        else:
            cx = x + mg + indent
        if bullet:
            d.text((x + mg, cy), "•", font=segs[0][1], fill=segs[0][2])
        for t, f, c in segs:
            d.text((cx, cy), t, font=f, fill=c); cx += f.getlength(t)
        cy += lh + after


def draw_chart(d, im, args):
    ctype, data, o = args[0], args[1], args[2]
    x, y, w, h = (o[k] * PX for k in "xywh")
    d.rectangle([x, y, x + w, y + h], fill="#FFFFFF", outline="#E3ECEA")
    cols = [hexc(c) for c in o.get("chartColors", ["1B998B", "0B3C49"])]
    n, ns = len(data[0]["values"]), len(data)
    vmax = o.get("valAxisMaxVal") or max(max(s["values"]) for s in data) * 1.15
    left, bottom, top = x + 55, y + h - 48, y + 28 + (24 if o.get("showTitle") else 0)
    plot_w, plot_h = w - 70, bottom - top
    if o.get("showTitle"):
        d.text((x + 10, y + 6), o.get("title", ""), font=font("Calibri", False, 12), fill="#0B3C49")
    for g in range(5):
        gy = bottom - plot_h * g / 4
        d.line([left, gy, left + plot_w, gy], fill="#E3ECEA"); d.text((x + 8, gy - 8), f"{vmax * g / 4:.2f}", font=font("Calibri", False, 10), fill="#5C6B73")
    f10 = font("Calibri", False, 10)
    for i in range(n):
        gx = left + plot_w * (i + 0.5) / n
        d.text((gx - 28, bottom + 4), str(data[0]["labels"][i])[:11], font=f10, fill="#1E2D33")
    if ctype == "bar":
        bw = plot_w / n * 0.7 / ns
        for si, s in enumerate(data):
            for i, v in enumerate(s["values"]):
                gx = left + plot_w * (i + 0.5) / n - bw * ns / 2 + si * bw
                col = cols[i % len(cols)] if ns == 1 and len(cols) > 1 else cols[si % len(cols)]
                hh = plot_h * min(v / vmax, 1)
                d.rectangle([gx, bottom - hh, gx + bw - 1, bottom], fill=col)
                if o.get("showValue"):
                    d.text((gx - 2, bottom - hh - 14), f"{v:.3f}", font=font("Calibri", False, 9), fill="#1E2D33")
    else:
        for si, s in enumerate(data):
            pts = [(left + plot_w * (i + 0.5) / n, bottom - plot_h * min(v / vmax, 1)) for i, v in enumerate(s["values"])]
            d.line(pts, fill=cols[si % len(cols)], width=3)
            for px, py in pts:
                d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=cols[si % len(cols)])
    if o.get("showLegend"):
        lx = x + w - 150 if o.get("legendPos") == "r" else x + w / 2 - 110
        ly = y + h / 2 - 20 if o.get("legendPos") == "r" else y + h - 20
        for si, s in enumerate(data):
            d.rectangle([lx, ly + si * 16 + (0 if o.get("legendPos") == "r" else 0), lx + 10, ly + si * 16 + 10], fill=cols[si % len(cols)])
            d.text((lx + 14, ly + si * 16 - 3), s["name"], font=font("Calibri", False, 10), fill="#1E2D33")


def render(log, outdir):
    ev = json.load(open(log)); Path(outdir).mkdir(parents=True, exist_ok=True)
    slides = {}
    for e in ev:
        slides.setdefault(e["slide"], []).append(e)
    for n, items in sorted(slides.items()):
        master = items[0].get("master", "LIGHT")
        im = Image.new("RGB", (int(13.333 * PX), int(7.5 * PX)), BG.get(master, "#FFFFFF"))
        d = ImageDraw.Draw(im, "RGBA")
        for e in items[1:]:
            k, a = e["kind"], e.get("args", [])
            if k == "addShape":
                t, o = a[0], a[1]
                x, y, w, h = (o[q] * PX for q in "xywh")
                fill = hexc(o.get("fill"), None) if o.get("fill") else None
                line = hexc(o.get("line"), None) if o.get("line") and o["line"].get("width", 1) else None
                if t == "line":
                    d.line([x, y, x + w, y + h], fill=hexc(o["line"]), width=3)
                    d.polygon([(x + w, y + h), (x + w - 9, y + h - 6 if h >= 0 else y + h + 6), (x + w - 9, y + h + 6 if h >= 0 else y + h - 6)], fill=hexc(o["line"]))
                elif t == "ellipse":
                    d.ellipse([x, y, x + w, y + h], fill=fill, outline=line)
                elif t == "roundRect":
                    d.rounded_rectangle([x, y, x + w, y + h], radius=min(o.get("rectRadius", 0.1) * PX, h / 2, w / 2), fill=fill, outline=line)
                else:
                    d.rectangle([x, y, x + w, y + h], fill=fill, outline=line)
            elif k == "addImage":
                o = a[0]
                try:
                    src = io.BytesIO(base64.b64decode(o["data"].split(",", 1)[1])) if "data" in o else o["path"]
                    pic = Image.open(src).convert("RGBA").resize((int(o["w"] * PX), int(o["h"] * PX)))
                    im.paste(pic, (int(o["x"] * PX), int(o["y"] * PX)), pic)
                except Exception as ex:
                    d.rectangle([o["x"] * PX, o["y"] * PX, (o["x"] + o["w"]) * PX, (o["y"] + o["h"]) * PX], outline="#FF00FF")
            elif k == "addChart":
                draw_chart(d, im, a)
            elif k == "addText":
                draw_text(d, a[0], (a[1] if len(a) > 1 else {}) or {}, master)
        im.save(Path(outdir) / f"slide{n:02d}.png")
    print("wrote", len(slides), "previews to", outdir)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
