"""Load data_v1 into the data-contract names.

    from src.data_gen.load_data import load_data_v1
    d = load_data_v1()          # d["R"], d["risk_level"], d["fund_risk"], d["fund_attributes"]

`fund_attributes` is a dict of 600-long arrays; categorical columns come as integer codes plus
`*_names` lookup arrays. The truth file is loaded only by load_truth_v1() and is for checking
results, never for model input.
"""
from pathlib import Path

import numpy as np

_DATA = Path(__file__).resolve().parents[2] / "data"


def load_data_v1(path=None):
    z = np.load(Path(path) if path else _DATA / "data_v1.npz", allow_pickle=False)
    attrs = {k[len("fund_"):]: z[k] for k in z.files if k.startswith("fund_")}
    attrs.update({k: z[k] for k in ("asset_class_names", "category_names", "region_names", "vehicle_names")})
    return {"R": z["R"], "risk_level": z["risk_level"].astype(np.int64),
            "fund_risk": z["fund_risk"].astype(np.int64), "fund_attributes": attrs, "seed": int(z["seed"])}


def load_truth_v1(path=None):
    z = np.load(Path(path) if path else _DATA / "data_v1_truth.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}
