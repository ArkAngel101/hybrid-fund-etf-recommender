"""Build report/Midterm/hybrid_fund_recommender_report.pdf: the written report with figures, a results table and references.

    python scripts/build_report_pdf.py
    python scripts/build_report_pdf.py --colab "https://colab.research.google.com/..." --slides "https://drive.google.com/..."

The prose is read from report/Midterm/0*.md (the same text as report/Midterm/full_report.md), the table and the figures from
results/. Links given on the command line become clickable links under the title; omitted links are left out.
Needs numpy, matplotlib and reportlab.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import assemble_report as ar                                         # noqa: E402
from src.data_gen.load_data import load_data_v1                      # noqa: E402

NAVY, TEAL, AMBER, CORAL, SLATE, PLUM = "#0B3C49", "#1B998B", "#F2B134", "#E4572E", "#5C6B73", "#7B5EA7"
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
OUT = ROOT / "report" / "Midterm" / "hybrid_fund_recommender_report.pdf"


# ------------------------------------------------------------------ data
def read_csv(path):
    rows = [l for l in open(path) if l.strip() and not l.startswith("#")]
    return list(csv.DictReader(rows))


def cfg(rows, key):
    return next(r for r in rows if r["config"].startswith(key))


U, F = read_csv(TAB / "configs_unfiltered.csv"), read_csv(TAB / "configs_suitability.csv")
ACT, SW = read_csv(TAB / "by_activity.csv"), read_csv(TAB / "sweep_cbf_weight.csv")
PD = read_csv(TAB / "paired_differences.csv")
P = json.load(open(ROOT / "results" / "tuned_params.json"))["params"]


# ------------------------------------------------------------------ figures
def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.edgecolor": "#444444"})


def figure1():
    d = load_data_v1()
    R, risk, attrs = d["R"], d["risk_level"], d["fund_attributes"]
    pf = (R > 0).sum(0)
    order = np.argsort(-pf)
    idx = attrs["is_index_fund"].astype(bool)
    rng = np.random.default_rng(42)
    sel = rng.choice(R.shape[0], 2500, replace=False)
    X = R[sel] - R[sel].mean(0)
    Uu, S, _ = np.linalg.svd(X, full_matrices=False)
    Z = Uu[:, :2] * S[:2]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    axs[0].bar(np.arange(600), pf[order], width=1.0, color=np.where(idx[order], AMBER, SLATE))
    axs[0].set(yscale="log", xlabel="fund rank by popularity", ylabel="investors holding the fund", title="(a) Long-tailed popularity")
    axs[0].text(60, pf.max() * 0.5, "22 index funds hold 26%\nof all interactions", fontsize=8, color=NAVY, va="top", fontweight="bold")
    ramp = ["#2A9D8F", "#8AB17D", "#E9C46A", "#F4A261", "#E4572E"]
    for lvl, col in zip(range(1, 6), ramp):
        m = risk[sel] == lvl
        axs[1].scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.6, color=col, label=f"risk {lvl}", linewidths=0)
    axs[1].set(xlabel="latent dimension 1", ylabel="latent dimension 2", title="(b) Investors by risk level")
    axs[1].legend(fontsize=7, markerscale=2.2, frameon=False, ncol=1, loc="upper right")
    fig.tight_layout()
    p = FIG / "report_fig1_data.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    return p


def figure2():
    names = ["A", "B", "C", "D", "E"]
    labels = ["A\npopularity", "B\nCF cosine", "C\nCF IUF adj.", "D\nCBF only", "E\nhybrid"]
    nd_u = [float(cfg(U, k)["NDCG@10"]) for k in names]
    nd_f = [float(cfg(F, k)["NDCG@10"]) for k in names]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(5)
    axs[0].bar(x - 0.2, nd_u, 0.4, color=NAVY, label="no filter")
    axs[0].bar(x + 0.2, nd_f, 0.4, color=TEAL, label="suitability filter on")
    axs[0].set(xticks=x, ylabel="NDCG@10", title="(a) Accuracy by configuration", ylim=(0, 0.15))
    axs[0].set_xticklabels(labels, fontsize=7)
    axs[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
    rows = [("B - A", "B vs popularity"), ("C - A", "C vs popularity"), ("E - A", "E vs popularity"), ("C - B", "C vs B"), ("E - C", "E vs C")]
    for i, (comp, lab) in enumerate(rows[::-1]):
        r = next(q for q in PD if q["setting"] == "unfiltered" and q["comparison"] == comp and q["metric"] == "NDCG@10")
        m, lo, hi = float(r["mean_difference"]), float(r["ci95_low"]), float(r["ci95_high"])
        sig = lo > 0 or hi < 0
        axs[1].errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=CORAL if sig else SLATE, capsize=3, ms=5)
    axs[1].axvline(0, color="#333333", lw=0.8)
    axs[1].set(yticks=range(5), title="(b) Paired difference in NDCG@10\n(95% bootstrap interval)", xlabel="difference")
    axs[1].set_yticklabels([r[1] for r in rows[::-1]], fontsize=7)
    fig.tight_layout()
    p = FIG / "report_fig2_results.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    return p


def figure3():
    w = [float(r["cbf_weight"]) for r in SW]
    nd = [float(r["NDCG@10"]) for r in SW]
    cr = [float(r["ColdRecall@10"]) for r in SW]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    axs[0].plot(w, nd, marker="o", color=NAVY, ms=4, label="NDCG@10")
    axs[0].plot(w, cr, marker="s", color=CORAL, ms=4, label="cold-fund recall@10")
    axs[0].axvline(P["cbf_weight"], color=AMBER, lw=2, alpha=0.8)
    axs[0].text(P["cbf_weight"] + 0.02, 0.012, f"tuned w = {P['cbf_weight']}", fontsize=7, color="#7a5a00")
    axs[0].set(xlabel="content-based blend weight w (validation)", ylabel="metric value", title="(a) Accuracy versus cold-start trade-off")
    axs[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    bins = [r["bin"] for r in ACT]
    xs = np.arange(len(bins))
    for off, key, col, lab in [(-0.27, "A popularity", SLATE, "A popularity"), (0.0, "C item-CF IUF adj", TEAL, "C item-CF"), (0.27, "E hybrid", NAVY, "E hybrid")]:
        axs[1].bar(xs + off, [float(r[key]) for r in ACT], 0.26, color=col, label=lab)
    axs[1].set(xticks=xs, ylabel="Precision@10", xlabel="training interactions per investor", title="(b) Accuracy by investor activity")
    axs[1].set_xticklabels([f"{r['bin']}\nn={r['n_users']}" for r in ACT], fontsize=7)
    axs[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    p = FIG / "report_fig3_tradeoff.png"
    fig.savefig(p, dpi=220)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ document
def register_fonts():
    fd = Path.home() / ".local/share/fonts/microsoft"
    try:
        pdfmetrics.registerFont(TTFont("Body", str(fd / "cambria.ttc"), subfontIndex=0))
        pdfmetrics.registerFont(TTFont("Body-Bold", str(fd / "cambriab.ttf")))
        pdfmetrics.registerFont(TTFont("Body-Italic", str(fd / "cambriai.ttf")))
        pdfmetrics.registerFont(TTFont("Body-BoldItalic", str(fd / "cambriaz.ttf")))
        pdfmetrics.registerFont(TTFont("Head", str(fd / "calibrib.ttf")))
        pdfmetrics.registerFont(TTFont("Head-Reg", str(fd / "calibri.ttf")))
        body, head = "Body", "Head"
    except Exception:                                    # fall back to the PDF standard fonts
        body, head = "Times-Roman", "Helvetica-Bold"
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic") \
        if body == "Body" else None
    return body, head


def md_inline(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", t)
    t = re.sub(r"(https?://[^\s<]+)", r"<a href='\1' color='#1B998B'>\1</a>", t)
    return t


def build(colab, slides):
    style()
    f1, f2, f3 = figure1(), figure2(), figure3()
    BODY, HEAD = register_fonts()
    base = ParagraphStyle("base", fontName=BODY, fontSize=10.2, leading=13.6, alignment=TA_JUSTIFY, spaceAfter=6, textColor=colors.HexColor("#1E2D33"))
    h1 = ParagraphStyle("h1", fontName=HEAD, fontSize=19, leading=23, textColor=colors.HexColor(NAVY), spaceAfter=4)
    by = ParagraphStyle("by", fontName=HEAD if HEAD != "Helvetica-Bold" else "Helvetica", fontSize=10.5, leading=14, textColor=colors.HexColor(SLATE))
    h2 = ParagraphStyle("h2", fontName=HEAD, fontSize=13, leading=16, textColor=colors.HexColor(TEAL), spaceBefore=9, spaceAfter=4)
    cap = ParagraphStyle("cap", parent=base, fontSize=8.6, leading=10.8, alignment=0, textColor=colors.HexColor(SLATE), spaceBefore=2, spaceAfter=9)
    ref = ParagraphStyle("ref", parent=base, fontSize=9, leading=11.4, leftIndent=14, firstLineIndent=-14, alignment=0, spaceAfter=3)

    story = [Paragraph(ar.TITLE, h1),
             Paragraph("AAI 6650 Recommender Systems · Midterm Group Project · Group A", by),
             Paragraph("Khushi Asopa · Bijay Kumar Chhetri · Guanglei Han · Jiahe Cao", by)]
    links = []
    if colab:
        links.append(f"Notebook (Google Colab): <a href='{colab}' color='#1B998B'>{colab}</a>")
    if slides:
        links.append(f"Slides: <a href='{slides}' color='#1B998B'>{slides}</a>")
    for l in links:
        story.append(Paragraph(l, ParagraphStyle("lk", parent=by, fontSize=9.5)))
    story.append(Spacer(1, 8))

    figs = {"Problem Framing": (f1, "Figure 1. The synthetic data."),
            "Evaluation Results": (f2, "Figure 2. Accuracy and paired differences.")}
    for head, fname in ar.SECTIONS:
        story.append(Paragraph(head, h2))
        for para in ar.body(fname).split("\n\n"):
            story.append(Paragraph(md_inline(" ".join(para.split("\n"))), base))
        if head in figs:
            path, caption = figs[head]
            story.append(KeepTogether([Image(str(path), width=6.7 * inch, height=6.7 * inch * (Image(str(path)).imageHeight / Image(str(path)).imageWidth)),
                                       Paragraph(caption, cap)]))
        if head == "Evaluation Results":
            hdr = ["Configuration", "Precision\n@10", "NDCG\n@10", "Catalogue\ncoverage", "Cold-fund\nrecall@10", "NDCG@10\nwith filter", "Cold recall\nwith filter"]
            lab = {"A": "A  popularity", "B": "B  item-CF, cosine", "C": "C  item-CF, IUF adjusted cosine", "D": "D  content-based only", "E": "E  hybrid"}
            data = [hdr]
            for k in "ABCDE":
                u, fl = cfg(U, k), cfg(F, k)
                data.append([lab[k], f"{float(u['Precision@10']):.4f}", f"{float(u['NDCG@10']):.4f}", f"{float(u['Coverage']):.3f}",
                             f"{float(u['ColdRecall@10']):.4f}", f"{float(fl['NDCG@10']):.4f}", f"{float(fl['ColdRecall@10']):.4f}"])
            r = cfg(U, "-- random"); rf = cfg(F, "-- random")
            data.append(["random reference", f"{float(r['Precision@10']):.4f}", f"{float(r['NDCG@10']):.4f}", f"{float(r['Coverage']):.3f}",
                         f"{float(r['ColdRecall@10']):.4f}", f"{float(rf['NDCG@10']):.4f}", f"{float(rf['ColdRecall@10']):.4f}"])
            t = Table(data, colWidths=[1.95 * inch] + [0.8 * inch] * 6, repeatRows=1)
            t.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, 0), HEAD), ("FONTSIZE", (0, 0), (-1, 0), 8), ("FONTNAME", (0, 1), (-1, -1), BODY), ("FONTSIZE", (0, 1), (-1, -1), 8.6),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF4F2")]),
                ("TEXTCOLOR", (0, -1), (-1, -1), colors.HexColor(SLATE)), ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor(NAVY)),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            story.append(KeepTogether([t, Paragraph("Table 1. Test results.", cap)]))
        if head == "Limitation Analysis":
            story.append(KeepTogether([Image(str(f3), width=6.7 * inch, height=6.7 * inch * (Image(str(f3)).imageHeight / Image(str(f3)).imageWidth)),
                                       Paragraph("Figure 3. Trade-off and activity analysis.", cap)]))

    cparas = [Paragraph(md_inline(" ".join(q.split("\n"))), base) for q in ar.body(ar.CONTRIB[1]).split("\n\n")]
    story.append(KeepTogether([Paragraph(ar.CONTRIB[0], h2)] + cparas[:2]))      # heading stays with its first paragraphs
    story.extend(cparas[2:])
    refs = [Paragraph(md_inline(r.replace("\n", " ")), ref) for r in ar.REFERENCES.split("\n\n")]
    story.append(KeepTogether([Paragraph("References", h2)] + refs[:2]))
    story.extend(refs[2:])

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor(SLATE))
        canvas.drawString(0.85 * inch, 0.5 * inch, "Group A · AAI 6650 · Hybrid mutual fund and ETF recommender")
        canvas.drawRightString(letter[0] - 0.85 * inch, 0.5 * inch, f"Page {doc.page}")
        canvas.restoreState()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.85 * inch, rightMargin=0.85 * inch, topMargin=0.8 * inch, bottomMargin=0.85 * inch,
                            title=ar.TITLE, author="Khushi Asopa, Bijay Kumar Chhetri, Guanglei Han, Jiahe Cao", subject="AAI 6650 midterm group project")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT, f"({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab", default=None)
    ap.add_argument("--slides", default=None)
    a = ap.parse_args()
    build(a.colab, a.slides)
