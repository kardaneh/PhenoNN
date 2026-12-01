#!/usr/bin/env python3
"""
Fingerprint of a prediction file, overall and stratified.

The Dataset 2 diagnostic needs two things from a prediction file: the
fingerprint of the climatology passthrough (Table 4 of the report) and the
anomaly skill (Table 6). Both follow from per-site sums, so this script streams
the CSV once and keeps, per site,

    n, sum(o), sum(o^2), sum(p), sum(p^2), sum(o*p),
    sum((o-p)^2), sum(clim_o^2)

with ``o`` and ``p`` the observed and predicted anomalies. ``pred_anom`` is
compared with zero, which is the anomaly climatology, so no extra column is
needed for the baseline.

Reported quantities, all computed from those sums:

- pooled anomaly R2, RMSE, bias, observed and predicted standard deviation;
- Pearson2 between predicted and observed anomalies;
- share of sites whose model SSE is below the climatology SSE;
- median and percent-positive of the per-site anomaly R2;
- oracle rescale: the best single ``a`` and ``b`` with ``p -> a*p + b``, and
  the R2 they give. A large gain means the model has the signal but the wrong
  amplitude or offset; no gain means the correlation itself is too low.

Stratification uses the site attributes already attached to the predictions
(``pft_dom``, ``purity``, ``bare_frac``) plus the site mean of ``lai_obs``:
dominant PFT, purity bins, bare-soil presence, mean-LAI deciles and the cross
of PFT and LAI decile. Every reported PFT label is the 1-based ORCHIDEE
number, whatever base the input column uses; ``predict_metadata.json``
declares that base and ``--pft-index-base`` overrides it.

Usage
-----
    python -m analysis.diagnostics.anomaly_fingerprint \\
        --predictions runs/experiments/report_checks/runs/\\
                      aelstm_A_s42_anomaly_subset05_e25/predictions.csv \\
        --output-dir runs/experiments/anomaly/dataset1_aelstm

    python -m analysis.diagnostics.anomaly_fingerprint \\
        --predictions .../cand_01/predictions.csv \\
        --output-dir .../cand_01_fingerprint --label cand_01
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REQUIRED = ("site_id", "obs_anom", "pred_anom")
OPTIONAL = ("lai_obs", "pft_dom", "purity", "bare_frac")

PURITY_BINS = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01))


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Overall and stratified anomaly fingerprint of a predictions CSV"
    )
    p.add_argument("--predictions", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--chunksize", type=int, default=2_000_000)
    p.add_argument(
        "--lai-bins",
        type=int,
        default=10,
        help="Number of quantile bins on the site mean LAI (0 disables).",
    )
    p.add_argument(
        "--pft-index-base",
        type=int,
        choices=(0, 1),
        default=None,
        help="Base of the pft_dom column: 0 for the core datasets, 1 for the "
        "ORCHIDEE numbering. Empty reads predict_metadata.json, then "
        "falls back to 0.",
    )
    return p.parse_args(argv)


def _pft_index_base(predictions: str, override: Optional[int]) -> int:
    """Resolve the pft_dom base from the CLI, the metadata, or the core default."""
    if override is not None:
        return int(override)
    meta_path = os.path.join(
        os.path.dirname(os.path.abspath(predictions)), "predict_metadata.json"
    )
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            return int(json.load(fh).get("pft_index_base", 0))
    return 0


def _site_accumulator(
    predictions: str, chunksize: int, pft_index_base: int = 0
) -> Dict[str, np.ndarray]:
    """Stream the CSV and return one row per site.

    ``pft_dom`` is stored as the 1-based ORCHIDEE number, whatever the base of
    the input column (0 for the core datasets, explicitly declared in
    ``predict_metadata.json`` for prediction files).
    """
    header = pd.read_csv(predictions, nrows=0)
    columns = [c for c in REQUIRED if c in header.columns]
    missing = [c for c in REQUIRED if c not in header.columns]
    if missing:
        raise ValueError(f"{predictions} lacks columns {missing}")
    columns += [c for c in OPTIONAL if c in header.columns]

    index: Dict[str, int] = {}
    sums: List[List[float]] = []
    attrs: List[List[float]] = []

    def blank() -> List[float]:
        # n, so, so2, sp, sp2, sop, sse_model, sse_clim, sum_lai
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    reader = pd.read_csv(predictions, usecols=columns, chunksize=chunksize)
    for chunk in reader:
        obs = chunk["obs_anom"].to_numpy(np.float64)
        pred = chunk["pred_anom"].to_numpy(np.float64)
        ids = chunk["site_id"].to_numpy()
        keep = np.isfinite(obs) & np.isfinite(pred)
        if not keep.all():
            chunk = chunk.loc[keep]
            obs = obs[keep]
            pred = pred[keep]
            ids = ids[keep]
        if obs.size == 0:
            continue

        unique, inverse = np.unique(ids, return_inverse=True)
        first = np.full(unique.size, -1, dtype=np.int64)
        first[inverse[::-1]] = np.arange(inverse.size)[::-1]

        def group_sum(values: np.ndarray) -> np.ndarray:
            return np.bincount(inverse, weights=values, minlength=unique.size)

        n = group_sum(np.ones_like(obs))
        so = group_sum(obs)
        so2 = group_sum(obs * obs)
        sp = group_sum(pred)
        sp2 = group_sum(pred * pred)
        sop = group_sum(obs * pred)
        diff = obs - pred
        sse = group_sum(diff * diff)

        lai_sum = (
            group_sum(chunk["lai_obs"].to_numpy(np.float64))
            if "lai_obs" in chunk.columns
            else np.zeros(unique.size)
        )
        if "pft_dom" in chunk.columns:
            raw_pft = chunk["pft_dom"].to_numpy(np.float64)[first]
            pft = raw_pft - pft_index_base + 1.0
        else:
            pft = np.full(unique.size, np.nan)
        purity = (
            chunk["purity"].to_numpy(np.float64)[first]
            if "purity" in chunk.columns
            else np.full(unique.size, np.nan)
        )
        bare = (
            chunk["bare_frac"].to_numpy(np.float64)[first]
            if "bare_frac" in chunk.columns
            else np.full(unique.size, np.nan)
        )

        for i, sid in enumerate(unique.tolist()):
            slot = index.get(sid)
            if slot is None:
                slot = len(sums)
                index[sid] = slot
                sums.append(blank())
                attrs.append([0.0, pft[i], purity[i], bare[i]])
            row = sums[slot]
            row[0] += n[i]
            row[1] += so[i]
            row[2] += so2[i]
            row[3] += sp[i]
            row[4] += sp2[i]
            row[5] += sop[i]
            row[6] += sse[i]
            row[7] += so[i] * so[i] / n[i]
            row[8] += lai_sum[i]

    keys = np.empty(len(sums), dtype=object)
    for sid, slot in index.items():
        keys[slot] = sid
    values = np.asarray(sums, dtype=np.float64)
    extra = np.asarray(attrs, dtype=np.float64)
    return {
        "site_id": keys,
        "n": values[:, 0],
        "sum_o": values[:, 1],
        "sum_o2": values[:, 2],
        "sum_p": values[:, 3],
        "sum_p2": values[:, 4],
        "sum_op": values[:, 5],
        "sum_sse_model": values[:, 6],
        "lai_mean": np.where(
            values[:, 0] > 0, values[:, 8] / np.maximum(values[:, 0], 1), np.nan
        ),
        "pft_dom": extra[:, 1],
        "purity": extra[:, 2],
        "bare_frac": extra[:, 3],
    }


def metrics(
    table: Dict[str, np.ndarray], mask: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Closed-form fingerprint of a subset of the per-site table."""
    if mask is None:
        mask = np.ones(table["n"].size, dtype=bool)
    n = table["n"][mask]
    so = table["sum_o"][mask]
    so2 = table["sum_o2"][mask]
    sp = table["sum_p"][mask]
    sp2 = table["sum_p2"][mask]
    sop = table["sum_op"][mask]
    sse_m = table["sum_sse_model"][mask]
    # The anomaly climatology predicts zero, so its SSE is sum(o^2).
    sse_c = so2

    total = float(n.sum())
    if total <= 0:
        return {"n_points": 0.0, "n_sites": int(mask.sum())}
    mean_o = float(so.sum()) / total
    mean_p = float(sp.sum()) / total
    sst = float(so2.sum()) - total * mean_o * mean_o
    var_o = sst
    var_p = float(sp2.sum()) - total * mean_p * mean_p
    cov = float(sop.sum()) - total * mean_o * mean_p
    rmse = math.sqrt(float(sse_m.sum()) / total)
    rmse_clim = math.sqrt(float(sse_c.sum()) / total)

    per_site_sst = so2 - so * so / np.maximum(n, 1)
    ok = (n > 0) & (per_site_sst > 0)
    site_r2 = 1.0 - sse_m[ok] / per_site_sst[ok]

    if var_p > 0:
        a = cov / var_p
        b = mean_o - a * mean_p
        sse_rescaled = (
            float(so2.sum())
            - 2.0 * a * float(sop.sum())
            - 2.0 * b * float(so.sum())
            + a * a * float(sp2.sum())
            + 2.0 * a * b * float(sp.sum())
            + b * b * total
        )
    else:
        a, b, sse_rescaled = 0.0, mean_o, float(sse_m.sum())

    return {
        "n_points": int(total),
        "n_sites": int(mask.sum()),
        "rmse": rmse,
        "rmse_climatology": rmse_clim,
        "r2": 1.0 - float(sse_m.sum()) / sst if sst > 0 else float("nan"),
        "pearson2": (cov * cov) / (var_o * var_p)
        if var_o > 0 and var_p > 0
        else float("nan"),
        "bias": mean_p - mean_o,
        "obs_sd_anom": math.sqrt(max(sst, 0.0) / total),
        "pred_sd_anom": math.sqrt(max(var_p, 0.0) / total),
        "median_site_r2": float(np.median(site_r2)) if site_r2.size else float("nan"),
        "pct_site_r2_gt0": float(np.mean(site_r2 > 0) * 100.0)
        if site_r2.size
        else float("nan"),
        "pct_sites_beating_clim": float(np.mean(sse_m < sse_c) * 100.0),
        "oracle_scale": a,
        "oracle_offset": b,
        "r2_oracle_rescale": (1.0 - sse_rescaled / sst if sst > 0 else float("nan")),
    }


def _purity_bucket(values: np.ndarray) -> np.ndarray:
    out = np.full(values.size, -1, dtype=np.int16)
    for i, (lo, hi) in enumerate(PURITY_BINS):
        out[(values >= lo) & (values < hi)] = i
    return out


def _quantile_bucket(values: np.ndarray, n_bins: int) -> np.ndarray:
    out = np.full(values.size, -1, dtype=np.int16)
    ok = np.isfinite(values)
    if n_bins <= 1 or not ok.any():
        out[ok] = 0
        return out
    edges = np.nanquantile(values[ok], np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    inner = np.searchsorted(edges, values[ok], side="right") - 1
    out[ok] = np.clip(inner, 0, len(edges) - 2)
    return out


def strata(table: Dict[str, np.ndarray], lai_bins: int) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    def add(group: str, value, mask: np.ndarray) -> None:
        if mask.sum() == 0:
            return
        stats = metrics(table, mask)
        if stats.get("n_points", 0) == 0:
            return
        rows.append({"group": group, "value": str(value), **stats})

    pft = table["pft_dom"]
    if np.isfinite(pft).any():
        for k in range(1, 16):
            add("pft_dom", k, pft == k)

        purity = table["purity"]
        if np.isfinite(purity).any():
            bucket = _purity_bucket(purity)
            for i, (lo, hi) in enumerate(PURITY_BINS):
                add("purity", f"[{lo},{hi})", bucket == i)

            bare = table["bare_frac"]
            if np.isfinite(bare).any():
                add("bare", "present", bare > 0)
                add("bare", "absent", bare == 0)

    if lai_bins > 1:
        lai = table["lai_mean"]
        if np.isfinite(lai).any():
            bucket = _quantile_bucket(lai, lai_bins)
            edges = np.unique(np.nanquantile(lai, np.linspace(0.0, 1.0, lai_bins + 1)))
            for i in range(len(edges) - 1):
                add("lai_decile", f"[{edges[i]:.3f},{edges[i + 1]:.3f})", bucket == i)
            if np.isfinite(pft).any():
                for k in (2, 5, 9, 10, 11, 12, 14, 15):
                    for i in range(len(edges) - 1):
                        add(
                            f"pft_{k}_x_lai",
                            f"[{edges[i]:.3f},{edges[i + 1]:.3f})",
                            (pft == k) & (bucket == i),
                        )
    return rows


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def print_summary(label: str, overall: Dict[str, float]) -> None:
    print(f"\n== {label or 'predictions'}")
    print(f"  points {overall['n_points']:,}  sites {overall['n_sites']:,}")
    print(
        f"  anomaly RMSE     {overall['rmse']:.4f}  (climatology "
        f"{overall['rmse_climatology']:.4f})"
    )
    print(f"  anomaly R2       {overall['r2']:+.4f}")
    print(f"  Pearson2         {overall['pearson2']:.4f}")
    print(
        f"  pred/obs SD      {overall['pred_sd_anom']:.4f} / "
        f"{overall['obs_sd_anom']:.4f}  bias {overall['bias']:+.4f}"
    )
    print(f"  sites beating    {overall['pct_sites_beating_clim']:.1f} %")
    print(
        f"  median site R2   {overall['median_site_r2']:+.4f}  "
        f"({overall['pct_site_r2_gt0']:.1f} % above 0)"
    )
    print(
        f"  oracle rescale   a={overall['oracle_scale']:.3f} "
        f"b={overall['oracle_offset']:+.4f}  R2={overall['r2_oracle_rescale']:+.4f}"
    )


def main(argv=None) -> None:
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    label = args.label or os.path.basename(
        os.path.dirname(os.path.abspath(args.predictions))
    )
    pft_index_base = _pft_index_base(args.predictions, args.pft_index_base)

    table = _site_accumulator(args.predictions, args.chunksize, pft_index_base)
    overall = metrics(table)

    per_site = pd.DataFrame(
        {
            "site_id": table["site_id"],
            **{
                k: table[k]
                for k in (
                    "n",
                    "sum_o",
                    "sum_o2",
                    "sum_p",
                    "sum_p2",
                    "sum_op",
                    "sum_sse_model",
                    "lai_mean",
                    "purity",
                    "bare_frac",
                )
            },
            # 1-based ORCHIDEE number, always.
            "pft_number": table["pft_dom"],
        }
    )
    per_site["site_rmse"] = np.sqrt(per_site["sum_sse_model"] / per_site["n"])
    per_site["site_beat_clim"] = (
        per_site["sum_sse_model"] < per_site["sum_o2"]
    ).astype(int)
    per_site.to_csv(os.path.join(args.output_dir, "per_site.csv"), index=False)

    rows = strata(table, args.lai_bins)
    write_csv(os.path.join(args.output_dir, "strata.csv"), rows)

    payload = {
        "label": label,
        "predictions": os.path.abspath(args.predictions),
        "pft_index_base": pft_index_base,
        "pft_number_base": 1,
        **overall,
    }
    with open(
        os.path.join(args.output_dir, "overall.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(payload, fh, indent=2)

    print_summary(label, overall)
    print(f"\n  wrote {args.output_dir}/overall.json, per_site.csv, strata.csv")


if __name__ == "__main__":
    main()
