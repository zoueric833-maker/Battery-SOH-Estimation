"""NASA battery SOH: verify the four source files, align cycles and build charge-only features."""
from pathlib import Path
from datetime import datetime, timedelta
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
SOURCE = "https://raw.githubusercontent.com/psanabriaUC/BatteryDatasetImplementation/0007aead10cb85aafdd11fb3de1d64186c7c6c05/battery_data/"
BLOBS = dict(B0005="8ecf6c78caf437a36fec60cf02470510b46e9162",
             B0006="8867cf00c30a521848d83b2d31be3e162710e7ad",
             B0007="d6289aa0c6b3126d98cfe7fdecfaec4a78d5eaad",
             B0018="13ef3ffda5be655edc2ed08a52073aedf73b548b")
FEATURES = {
    "cc_s": "恒流段时长 (s)",
    "cv_to_100ma_s": "恒压段至 0.1 A 时长 (s)",
    "window_s": "3.90–4.10 V 用时 (s)",
    "slope_mv_s": "恒流段平均升压速率 (mV/s)",
    "cc_delta_c": "恒流段温差 (°C)",
    "peak_temp_c": "充电最高温度 (°C)",
    "decay_per_h": "恒压电流对数衰减率 (1/h)"
}
RATED_AH = 2.0


def read_cell(cell):
    return loadmat(RAW / f"{cell}.mat", simplify_cells=True)[cell]["cycle"]


def stamp(r):
    x = r["time"]
    return datetime(*map(int, x[:5])) + timedelta(seconds=float(x[5]))


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.10g")


def crossing(t, x, level):
    """First upward crossing with linear interpolation, no extrapolation."""
    pairs = np.flatnonzero((x[:-1] < level) & (x[1:] >= level))
    if not len(pairs):
        raise ValueError("window_not_covered")
    k = pairs[0]
    return t[k] + (t[k+1]-t[k]) * (level-x[k]) / (x[k+1]-x[k])


def extract(d):
    t, v, i, temp = [np.asarray(d[key], float) for key in
                     ("Time", "Voltage_measured", "Current_charge", "Temperature_measured")]
    if not np.isfinite([t, v, i, temp]).all() or np.any(np.diff(t) <= 0):
        raise ValueError("invalid_samples")
    # Charger current excludes the startup transient and idle tail.
    plateau = np.flatnonzero(i >= 1.425)
    if len(plateau) < 3:
        raise ValueError("invalid_cc")
    a, b = plateau[0], plateau[-1]
    if (i[a:b] < 1.4).any() or not 4.16 < v[b] < 4.25:
        raise ValueError("invalid_transition")
    end = np.flatnonzero((t > t[b]) & (i <= 0.1))
    if not len(end):
        raise ValueError("short_cv")
    e = end[0]
    cc = slice(a, b+1)
    window = crossing(t[cc], v[cc], 4.1) - crossing(t[cc], v[cc], 3.9)
    # Restrict log fit to a common current range, away from the cutoff.
    keep = (t > t[b]) & (t < t[e]) & (i >= 0.2) & (i <= 1.0)
    if keep.sum() < 5 or window <= 0:
        raise ValueError("short_segment")
    peak = temp[a:e+1].max()
    return dict(cc_s=t[b]-t[a], cv_to_100ma_s=t[e]-t[b], window_s=window,
                slope_mv_s=1000*(v[b]-v[a])/(t[b]-t[a]),
                cc_delta_c=temp[b]-temp[a], peak_temp_c=peak,
                decay_per_h=-np.polyfit((t[keep]-t[b])/3600, np.log(i[keep]), 1)[0])


def process():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, manifest, ops = [], [], []
    for cell, expected in BLOBS.items():
        path = RAW / f"{cell}.mat"
        content = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if blob != expected:
            raise ValueError(f"File differs from pinned source: {cell}")
        manifest.append(dict(file=path.name, url=SOURCE+path.name, bytes=len(content),
                             git_blob=blob, sha256=hashlib.sha256(content).hexdigest()))
        records = read_cell(cell)
        pending, cycle = [], 0
        for j, r in enumerate(records, 1):
            d, typ = r["data"], r["type"]
            rec = dict(cell=cell, record=j, operation=typ, start=stamp(r), ambient_c=r["ambient_temperature"])
            if typ in ("charge", "discharge"):
                rec.update(n_samples=len(d["Time"]), duration_s=d["Time"][-1],
                           voltage_max_v=np.nanmax(d["Voltage_measured"]),
                           invalid_points=int((~np.isfinite([d[k] for k in
                              ("Time","Voltage_measured","Temperature_measured","Current_measured")])).any(axis=0).sum()))
            ops.append(rec)
            if typ == "charge":
                pending.append(j)
            elif typ == "discharge":
                cycle += 1
                cap = float(d["Capacity"])
                row = dict(cell=cell, cycle=cycle, discharge_record=j, discharge_start=stamp(r),
                           charge_records="|".join(map(str, pending)), capacity_ah=cap,
                           soh_pct=100*cap/RATED_AH, status="ok")
                if not np.isfinite(cap) or cap <= 0:
                    row["status"] = "invalid_capacity"
                elif len(pending) != 1:
                    row["status"] = "multiple_charges" if pending else "no_charge"
                else:
                    ch = records[pending[0]-1]
                    row["charge_start"] = stamp(ch)
                    if stamp(ch) + timedelta(seconds=float(ch["data"]["Time"][-1])) > stamp(r):
                        row["status"] = "time_overlap"
                    else:
                        try:
                            row.update(extract(ch["data"]))
                        except ValueError as err:
                            row["status"] = str(err)
                rows.append(row)
                pending = []
    save(pd.DataFrame(manifest), "sources")
    save(pd.DataFrame(ops), "operations")
    all_rows = pd.DataFrame(rows)
    save(all_rows, "cycle_audit")
    valid = all_rows.loc[all_rows.status.eq("ok"), ["cell", "cycle", *FEATURES, "soh_pct"]].copy()
    assert not valid.duplicated(["cell","cycle"]).any()
    assert np.isfinite(valid[[*FEATURES, "soh_pct"]]).all().all()
    assert len(all_rows) == 636 and valid.cell.nunique() == 4
    save(valid, "features")
    spec = dict(features=FEATURES, target="soh_pct", id_only=["cell","cycle"], rated_ah=RATED_AH,
                folds=[dict(train_cells=[b for b in BLOBS if b != c], test_cell=c) for c in BLOBS])
    (OUT / "schema.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf8")
    summary = all_rows.groupby("cell").agg(n=("cycle","size"), first_soh=("soh_pct","first"),
              last_soh=("soh_pct","last"), min_soh=("soh_pct","min"), max_soh=("soh_pct","max"),
              valid=("status",lambda s: s.eq("ok").sum()))
    save(summary.reset_index(), "summary")
    correlations = []
    for method in ("pearson","spearman"):
        for label, sub in [("all", valid), *valid.groupby("cell")]:
            coef = sub[[*FEATURES,"soh_pct"]].corr(method=method)["soh_pct"]
            for name in FEATURES:
                correlations.append(dict(method=method,cell=label,feature=name,r=coef[name],n=len(sub)))
    save(pd.DataFrame(correlations), "correlations")
    print(pd.crosstab(all_rows.cell,all_rows.status).to_string())
    print(summary.round(2))
    return all_rows, valid


if __name__ == "__main__":
    process()
