"""Masking ablation on the paper's own stack: H-optimus-1, L1, mean pool, ridge/logistic.

The frozen reference (E503) trained H1 + mean-of-raw + ridge on the CM5 cancer
mask and logged val AUROC 0.8514 on the 304-slide val split. The paper's
ablation section needs the tissue-mask control on the SAME stack, so the
cancer-vs-tissue contrast can be cited for the model that actually ships.

Arms are the published per-split tile embedding artifacts (same slides, same
tiles): cancer = run 859fac20 (l1_cancer_mask_5_h_optimus_1), tissue = run
76d6501d (l1_tissue_only_h_optimus_1). Both reduce to per-slide means of RAW
embeddings (E503's feature definition), then fit with the repo's E86
conventions imported from run_k_ladder (centered closed-form ridge alpha=1,
logistic C=1, Mann-Whitney AUROC).

Contrast statistic: paired bootstrap of delta AUROC (cancer - tissue) over the
val slides, same methodology as the k-ladder v5 report.

Outputs (under --out):
  means_<arm>_<split>.npz  per-slide means, resumable cache
  results.csv              head,arm,n_train,n_val,val_auroc
  val_preds_<head>.npz     stems + per-arm val scores (paired tests re-runnable)
  summary.json             per head: delta, bootstrap CI, two-sided p, exclusions
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts

from scripts.ml.run_k_ladder import auc, fit_predict

DATA_MAPPING = "/mnt/projects/mammaprint/data_mapping.csv"

# run_id -> artifact prefix; both runs publish the identical slide/tile cohort
ARMS = {
    "cancer": ("859fac2062e84837b3c2cbe66d4c165a", "l1_cancer_mask_5_h_optimus_1_embed"),
    "tissue": ("76d6501d3f954efabae3778075273ea5", "l1_tissue_only_h_optimus_1_embed"),
}
HEADS = ["ridge", "logistic"]


def arm_means(arm: str, split: str, workdir: Path) -> dict[str, np.ndarray]:
    """Per-slide means of raw tile embeddings; cached as npz for resumability."""
    cache = workdir / "means" / f"{arm}_{split}.npz"
    if cache.exists():
        with np.load(cache) as z:
            print(f"[cache] {arm}/{split}: {len(z.files)} slides")
            return {k: z[k] for k in z.files}
    run_id, prefix = ARMS[arm]
    local = download_artifacts(
        artifact_uri=f"mlflow-artifacts:/3/{run_id}/artifacts/{prefix}_{split}"
    )
    files = sorted(Path(local).glob("*.parquet"))
    if not files:
        raise SystemExit(f"{arm}/{split}: artifact directory contains no parquets")
    means: dict[str, np.ndarray] = {}
    for f in files:
        emb = np.asarray(pd.read_parquet(f)["embedding"].tolist(), dtype=np.float64)
        if not len(emb):
            print(f"[skip] {arm}/{split}/{f.stem}: 0 tiles")
            continue
        means[f.stem] = emb.mean(0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **means)
    print(f"[done] {arm}/{split}: {len(means)} slides from {len(files)} parquets")
    return means


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="/mnt/projects/mammaprint/mask_ablation_h1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    workdir = Path(args.workdir)
    out = Path(args.out) if args.out else workdir / "results"
    out.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(DATA_MAPPING)
    mapping["stem"] = mapping["path"].map(lambda p: Path(p).stem)
    mapping["label"] = (mapping["mammaprint_index"] >= 0).astype(int)  # E86 sign convention
    split_stems = {s: set(mapping.loc[mapping.split == s, "stem"]) for s in ("train", "val")}

    per_arm = {arm: {s: arm_means(arm, s, workdir) for s in ("train", "val")} for arm in ARMS}

    # Paired slide sets: stems present in BOTH arms and in the mapping split
    paired = {}
    for split in ("train", "val"):
        c, t = set(split_stems[split]), set(per_arm["cancer"][split]) & set(per_arm["tissue"][split])
        paired[split] = sorted(c & t)
        print(f"[{split}] paired={len(paired[split])} mapping={len(split_stems[split])} "
              f"cancer={len(per_arm['cancer'][split])} tissue={len(per_arm['tissue'][split])}")

    labels = mapping.set_index("stem")["label"]
    rng = np.random.default_rng(args.seed)

    rows, summary = [], {}
    for head in HEADS:
        stems_tr, stems_va = paired["train"], paired["val"]
        y_tr = labels.loc[stems_tr].to_numpy()
        y_va = labels.loc[stems_va].to_numpy()
        preds = {}
        for arm in ("cancer", "tissue"):
            X_tr = np.stack([per_arm[arm]["train"][s] for s in stems_tr])
            X_va = np.stack([per_arm[arm]["val"][s] for s in stems_va])
            preds[arm] = fit_predict(X_tr, y_tr, X_va, head, 1.0)
        a_c = auc(preds["cancer"], y_va)
        a_t = auc(preds["tissue"], y_va)
        d = a_c - a_t

        n = len(y_va)
        idx = rng.integers(0, n, size=(args.bootstrap_reps, n))
        boots = np.empty(args.bootstrap_reps)
        for b in range(args.bootstrap_reps):
            ii = idx[b]
            boots[b] = auc(preds["cancer"][ii], y_va[ii]) - auc(preds["tissue"][ii], y_va[ii])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))

        np.savez(out / f"val_preds_{head}.npz",
                 stems=np.array(stems_va), cancer=preds["cancer"],
                 tissue=preds["tissue"], y=y_va)

        for arm, a in (("cancer", a_c), ("tissue", a_t)):
            rows.append({"head": head, "arm": arm, "n_train": len(stems_tr),
                         "n_val": n, "val_auroc": round(a, 4)})
        summary[head] = {
            "val_auroc_cancer": round(a_c, 4), "val_auroc_tissue": round(a_t, 4),
            "delta": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "p_two_sided": round(p, 4), "bootstrap_reps": args.bootstrap_reps, "seed": args.seed,
        }
        print(f"[{head}] cancer={a_c:.4f} tissue={a_t:.4f} delta={d:+.4f} "
              f"CI[{lo:+.4f},{hi:+.4f}] p={p:.3f}")

    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    summary["e503_anchor_val_auroc"] = 0.8514
    summary["notes"] = "mean-of-raw embeddings, E86 sign labels; E503 anchor is normalized dual ridge"
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out}/results.csv and {out}/summary.json")


if __name__ == "__main__":
    main()