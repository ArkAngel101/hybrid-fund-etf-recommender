"""Assemble report/Final/*.md into report/Final/full_report_phase2.md and count words.

    python scripts/assemble_report_phase2.py

Target (Final Capstone brief): 1,800 to 2,200 words across the six sections, excluding title,
references and the individual-contributions appendix. Fails loudly if a placeholder is left.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "report" / "Final"
SECTIONS = ["01_executive_summary.md", "02_system_design.md", "03_evaluation.md",
            "04_deployment.md", "05_ethics.md", "06_limitations.md"]
TITLE = """# A Hybrid Mutual Fund and ETF Recommender, Phase 2: Fixing Cold Start

AAI 6650 Recommender Systems, Final Capstone, Group A
Khushi Asopa, Bijay Kumar Chhetri, Guanglei Han, Jiahe Cao

Implementation notebook (Google Colab): PASTE-COLAB-LINK-HERE
"""


def words(md):
    md = re.sub(r"^\|[-| :]+\|$", "", md, flags=re.M)          # table rules
    md = re.sub(r"\]\([^)]*\)", "]", md)                          # image paths
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9.,%'’@/+=·×-]*", md))


def main():
    parts, total = [], 0
    for name in SECTIONS:
        text = (DIR / name).read_text().strip()
        n = words(text)
        total += n
        print(f"  {name:<26} {n:>5} words")
        parts.append(text)
    refs = (DIR / "references.md").read_text().strip()
    left = re.findall(r"\[[A-Z_0-9]+\]|\[blank\]", "\n".join(parts))
    print(f"  {'total (six sections)':<26} {total:>5} words  (target 1,800-2,200)")
    if left:
        sys.exit(f"placeholders left: {sorted(set(left))}")
    out = DIR / "full_report_phase2.md"
    contrib = (DIR / "07_individual_contributions.md").read_text().strip()
    print(f"  {'(appendix) contributions':<26} {words(contrib):>5} words, not counted")
    out.write_text(TITLE + "\n" + "\n\n".join(parts) + "\n\n" + refs + "\n\n" + contrib + "\n")
    print(f"wrote {out}")
    if "--docx" in sys.argv:
        import subprocess
        ref = ROOT / "report" / "Midterm" / "hybrid_fund_recommender_report.docx"      # midterm styling
        for src, dst in ((out, DIR / "Report_phase2_fund_recommender.docx"),
                         (DIR / "individual_statement_bijay.md", DIR / "Individual_Contribution_Bijay.docx")):
            subprocess.run(["pandoc", str(src), "-o", str(dst), f"--resource-path={DIR}",
                            f"--reference-doc={ref}"], check=True, cwd=DIR)
            print(f"wrote {dst}")


if __name__ == "__main__":
    main()
