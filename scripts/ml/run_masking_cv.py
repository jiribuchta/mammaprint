"""Full-cohort 5-fold CV reporting of the cancer-vs-tissue masking contrast.

Pre-registered in PREREGISTRATION_cv_reporting.md (frozen 2026-12-12). Every
slide gets one out-of-fold prediction per arm per head: folds are slide-level,
seed 0, unstratified (class balance flat across the cohort, pos-rate
0.526-0.528). Heads are the E86 conventions imported from run_k_ladder
(centered closed-form ridge alpha=1, logistic C=1); labels are the sign of
mammaprint_index.

Stacks:
  h1        per-split tile artifacts of runs 859fac20 (cancer) / 76d6501d
            (tissue), reduced to per-slide means of RAW embeddings (E503
            feature definition). Reuses the means cache left by
            run_mask_ablation_h1 (--means-cache) when present.
  virchow2  cluster caches embeddings/l2_cancer_mask_embed (the two zero-row
            slides are skipped with a WARN) and l2_tissue_embed. These are
            ~484 GB of NFS parquets; they are read in a process pool with a
            numpy-native per-slide mean and cached to npz, so the read is
            I/O-bound (minutes) instead of the old sequential `.tolist()` path
            (hours). The means are identical, so every reported number is
            unchanged -- only the I/O changed.

Statistic: delta AUROC (cancer - tissue) of pooled out-of-fold predictions,
paired bootstrap over slides (2000 reps, seed 0, percentile CI). Per-fold
deltas are reported descriptively as a fold-variability check. Headline:
H1 ridge cancer-arm out-of-fold AUROC with its own bootstrap CI.

Outputs (under --out):
  results.csv                 stack, head, n, oof aurocs, delta, CI, p_raw, p_holm
  summary.json                everything incl. per-fold deltas and headline
  oof_preds_<stack>_<head>.npz  stems, cancer, tissue, y, fold (paired tests re-runnable)
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from mlflow.artifacts import download_artifacts

from scripts.ml.run_k_ladder import auc, fit_predict

DATA_MAPPING = "/mnt/projects/mammaprint/data_mapping.csv"
H1_RUNS = {
    "cancer": ("859fac2062e84837b3c2cbe66d4c165a", "l1_cancer_mask_5_h_optimus_1_embed"),
    "tissue": ("76d6501d3f954efabae3778075273ea5", "l1_tissue_only_h_optimus_1_embed"),
}
SPLITS = ("train", "val", "test")
FOLDS = 5
SEED = 0
BOOTSTRAP_REPS = 2000
ALPHA = 1.0
HEADS = ("ridge", "logistic")


def h1_arm_means(arm: str, cache: Path) -> dict[str, np.ndarray]:
    """Per-slide means over train+val+test artifacts; reuses run_mask_ablation_h1 cache."""
    means: dict[str, np.ndarray] = {}
    for split in SPLITS:
        path = cache / f"{arm}_{split}.npz"
        if path.exists():
            with np.load(path) as z:
                print(f"[cache] h1/{arm}/{split}: {len(z.files)} slides")
                means.update({k: z[k] for k in z.files})
            continue
        run_id, prefix = H1_RUNS[arm]
        local = download_artifacts(
            artifact_uri=f"mlflow-artifacts:/3/{run_id}/artifacts/{prefix}_{split}"
        )
        files = sorted(Path(local).glob("*.parquet"))
        if not files:
            raise SystemExit(f"h1/{arm}/{split}: artifact directory contains no parquets")
        per_split: dict[str, np.ndarray] = {}
        for f in files:
            emb = np.asarray(pd.read_parquet(f)["embedding"].tolist(), dtype=np.float64)
            if not len(emb):
                print(f"[skip] h1/{arm}/{split}/{f.stem}: 0 tiles")
                continue
            per_split[f.stem] = emb.mean(0)
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **per_split)
        print(f"[done] h1/{arm}/{split}: {len(per_split)} slides from {len(files)} parquets")
        means.update(per_split)
    return means


VIRCHOW2_CACHES = {
    "cancer": "/mnt/projects/mammaprint/embeddings/l2_cancer_mask_embed",
    "tissue": "/mnt/projects/mammaprint/embeddings/l2_tissue_embed",
}


def _mean_of_one(path: str) -> tuple[str, np.ndarray]:
    """Worker: per-slide mean of one parquet, numpy-native (no .tolist() boxing)."""
    # Two l2_cancer_mask_embed parquets (P2023_02444-2, P2024_00169) are 0-row with
    # embedding typed as a scalar double, not list<float>; skip them on the cheap
    # footer metadata before reading the column, or the ListArray guard would raise.
    if pq.ParquetFile(path).metadata.num_rows == 0:
        return Path(path).stem, np.empty(0)
    col = pq.read_table(path, columns=["embedding"]).column("embedding").combine_chunks()
    if not isinstance(col, pa.ListArray):
        raise ValueError(f"{path}: embedding column is not a ListArray (got {type(col).__name__})")
    n = len(col)
    if n == 0:
        return Path(path).stem, np.empty(0)
    flat = col.values.to_numpy(zero_copy_only=False)  # 1-D float32, all rows flattened
    if flat.size % n:
        raise ValueError(f"{path}: variable-width embedding rows ({flat.size} floats / {n} rows)")
    return Path(path).stem, flat.reshape(n, -1).mean(0, dtype=np.float64)


def virchow2_arm_means(arm: str, cache: Path, workers: int = 8) -> dict[str, np.ndarray]:
    """Per-slide means from the local cache; zero-row slides skipped (known defect).

    Reads in a process pool (NFS scales with parallel streams) and caches the
    result to npz so reruns are instant. Means are computed identically to the
    old sequential `.tolist()` path -- only the I/O changed.
    """
    cache_path = cache / f"virchow2_{arm}_means.npz"
    if cache_path.exists():
        with np.load(cache_path) as z:
            print(f"[cache] virchow2/{arm}: {len(z.files)} slides from {cache_path}")
            return {k: z[k] for k in z.files}

    root = Path(VIRCHOW2_CACHES[arm])
    files = sorted(root.glob("*.parquet"))
    if not files:
        raise SystemExit(f"virchow2/{arm}: no parquets under {root}")
    t0 = time.time()
    means: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (stem, mean) in enumerate(pool.map(_mean_of_one, [str(f) for f in files],
                                                  chunksize=8), 1):
            if mean.size == 0:
                print(f"[skip] virchow2/{arm}/{stem}: 0 rows (known cache defect)")
                continue
            means[stem] = mean
            if i % 200 == 0 or i == len(files):
                print(f"[virchow2/{arm}] {i}/{len(files)} files "
                      f"({time.time() - t0:.0f}s)", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **means)
    print(f"[done] virchow2/{arm}: {len(means)} slides in {time.time() - t0:.0f}s "
          f"(cached to {cache_path})")
    return means


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--means-cache", default="/mnt/projects/mammaprint/mask_ablation_h1/means")
    ap.add_argument("--v2-means-cache", default="/mnt/projects/mammaprint/mask_cv/means")
    ap.add_argument("--out", default="/mnt/projects/mammaprint/mask_cv/results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(DATA_MAPPING)
    mapping["stem"] = mapping["path"].map(lambda p: Path(p).stem)
    mapping["label"] = (mapping["mammaprint_index"] >= 0).astype(int)  # E86 sign convention
    split_of = mapping.set_index("stem")["split"]
    labels_all = mapping.set_index("stem")["label"]

    cache = Path(args.means_cache)
    v2_cache = Path(args.v2_means_cache)
    per_arm = {
        "h1": {arm: h1_arm_means(arm, cache) for arm in ("cancer", "tissue")},
        "virchow2": {arm: virchow2_arm_means(arm, v2_cache) for arm in ("cancer", "tissue")},
    }

    rng = np.random.default_rng(SEED)
    summary: dict = {"folds": FOLDS, "seed": SEED, "bootstrap_reps": BOOTSTRAP_REPS,
                     "stacks": {}}
    rows: list[dict] = []
    p_raw: list[float] = []
    cells: list[tuple[str, str]] = []

    for stack in ("h1", "virchow2"):
        paired = sorted(set(per_arm[stack]["cancer"]) & set(per_arm[stack]["tissue"])
                        & set(mapping.stem))
        n = len(paired)
        by_split = {k: int(v) for k, v in
                    split_of.loc[paired].value_counts().to_dict().items()}
        print(f"[{stack}] paired slides={n} by split={by_split}")
        fold_of = np.empty(n, dtype=int)
        for k, chunk in enumerate(np.array_split(rng.permutation(n), FOLDS)):
            fold_of[chunk] = k
        y = labels_all.loc[paired].to_numpy()

        stack_cells: dict[str, dict] = {}
        for head in HEADS:
            oof = {arm: np.empty(n) for arm in ("cancer", "tissue")}
            for k in range(FOLDS):
                tr = [s for i, s in enumerate(paired) if fold_of[i] != k]
                te_idx = np.where(fold_of == k)[0]
                y_tr = labels_all.loc[tr].to_numpy()
                for arm in ("cancer", "tissue"):
                    X_tr = np.stack([per_arm[stack][arm][s] for s in tr])
                    X_te = np.stack([per_arm[stack][arm][s] for s in paired[te_idx]])
                    oof[arm][te_idx] = fit_predict(X_tr, y_tr, X_te, head, ALPHA)
            a_c, a_t = auc(oof["cancer"], y), auc(oof["tissue"], y)
            delta = a_c - a_t

            idx = rng.integers(0, n, size=(BOOTSTRAP_REPS, n))
            boots = np.empty(BOOTSTRAP_REPS)
            for b in range(BOOTSTRAP_REPS):
                ii = idx[b]
                boots[b] = auc(oof["cancer"][ii], y[ii]) - auc(oof["tissue"][ii], y[ii])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            lo, hi = float(lo), float(hi)
            p = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))

            fold_deltas = [float(auc(oof["cancer"][fold_of == k], y[fold_of == k])
                                 - auc(oof["tissue"][fold_of == k], y[fold_of == k]))
                           for k in range(FOLDS)]
            np.savez(out / f"oof_preds_{stack}_{head}.npz",
                     stems=np.array(paired), cancer=oof["cancer"], tissue=oof["tissue"],
                     y=y, fold=fold_of)
            stack_cells[head] = {"auroc_cancer_oof": round(a_c, 4),
                                 "auroc_tissue_oof": round(a_t, 4),
                                 "delta": round(delta, 4),
                                 "ci95": [round(lo, 4), round(hi, 4)],
                                 "p_raw": round(p, 4),
                                 "fold_deltas": [round(d, 4) for d in fold_deltas]}
            rows.append({"stack": stack, "head": head, "n": n,
                         "auroc_cancer_oof": round(a_c, 4), "auroc_tissue_oof": round(a_t, 4),
                         "delta": round(delta, 4), "ci95_lo": round(lo, 4),
                         "ci95_hi": round(hi, 4), "p_raw": round(p, 4)})
            p_raw.append(p)
            cells.append((stack, head))
            print(f"[{stack}/{head}] cancer={a_c:.4f} tissue={a_t:.4f} delta={delta:+.4f} "
                  f"CI[{lo:+.4f},{hi:+.4f}] p={p:.3f} folds={[round(d, 4) for d in fold_deltas]}")
        summary["stacks"][stack] = {"n_paired": n, "paired_by_split": by_split,
                                    "cells": stack_cells}

    # Holm step-down across the four declared cells
    order = np.argsort(p_raw)
    adj = np.asarray(p_raw)[order] * (len(p_raw) - np.arange(len(p_raw)))
    adj = np.maximum.accumulate(adj)
    holm = {}
    for rank, i in enumerate(order):
        s, h = cells[i]
        val = round(float(min(adj[rank], 1.0)), 4)
        rows[i]["p_holm"] = val
        holm[f"{s}/{h}"] = val
    summary["holm_adjusted_p"] = holm

    # Headline: shipped pipeline (E503 config: H1 + mean-of-raw + ridge), cancer arm
    with np.load(out / "oof_preds_h1_ridge.npz") as z:
        c, yy = z["cancer"], z["y"]
    a_head = auc(c, yy)
    h_idx = rng.integers(0, len(yy), size=(BOOTSTRAP_REPS, len(yy)))
    h_boots = np.empty(BOOTSTRAP_REPS)
    for b in range(BOOTSTRAP_REPS):
        ii = h_idx[b]
        h_boots[b] = auc(c[ii], yy[ii])
    h_lo, h_hi = np.percentile(h_boots, [2.5, 97.5])
    summary["headline_h1_ridge_cancer_oof"] = {
        "auroc": round(float(a_head), 4),
        "ci95": [round(float(h_lo), 4), round(float(h_hi), 4)],
        "n": int(len(yy)),
        "note": "shipped pipeline (E503 config) under the CV reporting protocol"}
    print(f"[headline] h1/ridge cancer oof AUROC={a_head:.4f} CI[{h_lo:+.4f},{h_hi:+.4f}]")

    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    summary["notes"] = ("out-of-fold 5-fold CV over the full cohort; heads fit per fold on "
                        "fold-train only; recipe selection on val predates this run "
                        "(see PREREGISTRATION_cv_reporting.md)")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out}/results.csv and {out}/summary.json")


if __name__ == "__main__":
    main()
