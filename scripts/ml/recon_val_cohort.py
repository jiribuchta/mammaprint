"""Read-only recon #2: identify the colleague's val cohort and our same-cohort numbers.

Questions:
1. How many slides are in the colleague's per-split embedding artifacts (the sweep
   val cohort; the l3 tissue card declares 304)?
2. Is that cohort the same split authority as our data_mapping.csv (i.e. our val),
   and how much of it our local embeddings cover?
3. What valid-side AUROC did our overnight baselines log (same-cohort comparison
   may already exist in MLflow)?

Creates nothing, mutates nothing. Requires MLFLOW_TRACKING_URI in the environment.
"""

import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient

DATA_MAPPING = "/mnt/projects/mammaprint/data_mapping.csv"
LOCAL_EMB = {
    "mou_2_224": "/mnt/projects/mammaprint/embeddings4/mou_2_224",
    "mou_3_224": "/mnt/projects/mammaprint/embeddings4/mou_3_224",
}
VAL_ARTIFACTS = {
    "tissue_l3": "mlflow-artifacts:/3/d74838d175b342569af851b7a36f31e9/artifacts/embeddings_val",
    "tissue_l2": "mlflow-artifacts:/3/8134ea19af804e8aaf51680157575cf2/artifacts/l2_tissue_only_mask_embed_val",
    "cm5_l3": "mlflow-artifacts:/3/c6680ed10e66455fa06e61b367f44ae0/artifacts/embeddings_val",
}
OUR_RUNS = {
    "l2_mean": "43c42914787b466fbbc3166df54c11fa",
    "l3_attention": "de6a9d6c118f4f049476bc53522dd4e1",
    "l2_attention": "528e336ffdaf44d49f2090eda7ea9ac7",
}


def artifact_stems(uri: str) -> set[str]:
    local = Path(download_artifacts(artifact_uri=uri))
    stems = {p.stem for p in local.glob("*.parquet")}
    sample = sorted(local.glob("*.parquet"))[:1]
    if sample:
        df = pd.read_parquet(sample[0])
        print(f"  sample columns: {list(df.columns)} rows={len(df)}")
    return stems


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-s3.rationai-mlflow"))
    client = MlflowClient()

    mapping = pd.read_csv(DATA_MAPPING)
    print(f"data_mapping rows={len(mapping)} columns={list(mapping.columns)}")
    val_stems = {Path(p).stem for p in mapping.loc[mapping["split"] == "val", "path"]}
    print(f"our val slides (split==val): {len(val_stems)}")
    emb_stems = {name: {p.stem for p in Path(d).glob("*.parquet")} for name, d in LOCAL_EMB.items()}
    for name, stems in emb_stems.items():
        print(f"local embeddings {name}: {len(stems)} slides")

    his_stems: dict[str, set[str]] = {}
    for name, uri in VAL_ARTIFACTS.items():
        print(f"\n=== val artifact {name} ===")
        stems = artifact_stems(uri)
        his_stems[name] = stems
        print(f"  slides={len(stems)}")
        print(f"  overlap with our val split: {len(stems & val_stems)}")
        for emb_name, emb in emb_stems.items():
            print(f"  overlap with local {emb_name}: {len(stems & emb)}")

    print("\n=== embedding identity: local mou_3_224 vs colleague tissue_l3 val ===")
    his_local = Path(download_artifacts(artifact_uri=VAL_ARTIFACTS["tissue_l3"]))
    local3 = Path(LOCAL_EMB["mou_3_224"])
    shared = sorted(his_stems["tissue_l3"] & emb_stems["mou_3_224"])[:3]
    for stem in shared:
        a = pd.read_parquet(his_local / f"{stem}.parquet")
        b = pd.read_parquet(local3 / f"{stem}.parquet")
        same_tiles = len(a) == len(b)
        va = a["embedding"].to_numpy(dtype="float64") if "embedding" in a else a.iloc[:, -1].to_numpy(dtype="float64")
        vb = b["embedding"].to_numpy(dtype="float64") if "embedding" in b else b.iloc[:, -1].to_numpy(dtype="float64")
        cos = float(
            np.dot(va.mean(axis=0), vb.mean(axis=0))
            / (np.linalg.norm(va.mean(axis=0)) * np.linalg.norm(vb.mean(axis=0)))
        ) if same_tiles else float("nan")
        print(f"  {stem}: his_tiles={len(a)} local_tiles={len(b)} same={same_tiles} mean_cosine={cos:.6f}")

    print("\n=== our overnight runs: valid metric histories ===")
    for name, run_id in OUR_RUNS.items():
        run = client.get_run(run_id)
        metric_names = list(run.data.metrics.keys())
        auroc_keys = [k for k in metric_names if "auroc" in k.lower()]
        print(f"\n--- {name} ({run_id}) auroc metrics: {auroc_keys}")
        for key in auroc_keys:
            hist = client.get_metric_history(run_id, key)
            if not hist:
                continue
            best = max(hist, key=lambda m: m.value)
            latest = hist[-1]
            print(f"  {key}: n={len(hist)} best={best.value:.4f}@epoch{best.step} last={latest.value:.4f}@epoch{latest.step}")

    print("\nRECON2_DONE")


if __name__ == "__main__":
    main()