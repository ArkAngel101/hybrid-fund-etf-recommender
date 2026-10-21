"""Generate Guanglei's data sanity plots from data_v1.

Run from repository root:
    python scripts/generate_sanity_plots.py
"""

import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_gen.load_data import load_data_v1
from src.data_split.sanity_plots import generate_all_sanity_plots



def main():
    data = load_data_v1()
    seed = int(data["seed"])
    if "R" not in data or "risk_level" not in data:
        raise KeyError("data_v1 must contain 'R' and user 'risk_level'.")

    R = np.asarray(data["R"], dtype=np.float32)
    risk_level = np.asarray(data["risk_level"])

    stats = generate_all_sanity_plots(
        R,
        risk_level,
        seed=seed,
        output_dir="results/figures",
    )

    path = Path("results/data_sanity_summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("Sanity plots generated.")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
