"""Assemble report/Midterm/full_report.md from the four section files and check the word count.

    python scripts/assemble_report.py
"""
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "report" / "Midterm"
TITLE = "A Hybrid Mutual Fund and ETF Recommender for a Retail Brokerage App"
BYLINE = "AAI 6650 Recommender Systems — Midterm Group Project — Group A\nKhushi Asopa · Bijay Kumar Chhetri · Guanglei Han · Jiahe Cao"
SECTIONS = [("Problem Framing", "01_problem_framing.md"), ("System Design Justification", "02_system_design_justification.md"),
            ("Evaluation Results", "03_evaluation_results.md"), ("Limitation Analysis", "04_limitation_analysis.md")]
CONTRIB = ("Individual Contributions", "05_individual_contributions.md")      # reported separately from the counted analysis
REFERENCES = """Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*(4), 331–370. https://doi.org/10.1023/A:1021240730564

Cremonesi, P., Koren, Y., & Turrin, R. (2010). Performance of recommender algorithms on top-N recommendation tasks. In *Proceedings of the 4th ACM Conference on Recommender Systems* (pp. 39–46). ACM. https://doi.org/10.1145/1864708.1864721

Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). Evaluating collaborative filtering recommender systems. *ACM Transactions on Information Systems, 22*(1), 5–53. https://doi.org/10.1145/963770.963772

Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 263–272). IEEE. https://doi.org/10.1109/ICDM.2008.22

Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. In *Proceedings of the 10th International Conference on World Wide Web* (pp. 285–295). ACM. https://doi.org/10.1145/371920.372071"""


def body(path):
    """Section text without the heading, author line and HTML comments."""
    t = (R / path).read_text()
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    lines = [l for l in t.strip().split("\n") if not l.startswith("# ") and not l.startswith("**Author:**")]
    return "\n".join(lines).strip()


def words(s):
    return len(re.findall(r"\b[\w'’.-]+\b", re.sub(r"[#*`_]", "", s)))


def main():
    parts, total = [], 0
    for head, f in SECTIONS:
        b = body(f)
        n = words(b)
        total += n
        print(f"  {head:<30} {n:>4} words")
        parts.append(f"## {head}\n\n{b}")
    contrib = body(CONTRIB[1])
    parts.append(f"## {CONTRIB[0]}\n\n{contrib}")
    doc = f"# {TITLE}\n\n{BYLINE}\n\n---\n\n" + "\n\n".join(parts) + "\n\n---\n\n## References\n\n" + REFERENCES + "\n"
    (R / "full_report.md").write_text(doc)
    print(f"  {'body total (sections only)':<30} {total:>4} words   (target 800-1,000; references excluded)")
    print(f"  with title and byline          {total + words(TITLE) + words(BYLINE):>4} words")
    print(f"  {CONTRIB[0] + ' (separate)':<30} {words(contrib):>4} words")


if __name__ == "__main__":
    main()
