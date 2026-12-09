"""Prepare K-ladder tile archives: download embed parquets + join cancer_overlap scores.

Reads from MLflow artifacts (verified 2026-12):
  embeddings: l2_cancer_mask_5_embed_{train,val} — one parquet per slide (x, y, embedding[2560])
  scores:     mou_2_224_cancer_mask/tiles.parquet (slide_id=hash, x, y, cancer_overlap)
              mou_2_224_cancer_mask/slides.parquet (id=hash, path=*.mrxs)
  roster:     magnification-mask-screen/20261204/report/roster.csv (slide_id, record_num, split)

Join: basename(slides.path, '.mrxs') == roster.slide_id == embed filename.
Output: one parquet per slide with columns (x, y, embedding, score) for run_k_ladder.py.

Usage:  python -m scripts.ml.prepare_k_ladder_tiles --config configs/experiment/k_ladder.yaml
        python -m scripts.ml.prepare_k_ladder_tiles --self-test

Run as a cluster job (train side is 118 GB); same pattern as E86's pool step.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import yaml

# MLflow artifact URIs (verified in notebook pod, kubas-cluster)
EMBED_TRAIN_URI = "mlflow-artifacts:/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train"
EMBED_VAL_URI = "mlflow-artifacts:/3/d47d498ad0524ad2b14a140779a66e4f/artifacts/l2_cancer_mask_5_embed_val"
SCORE_TABLE_URI = "mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask"
ROSTER_PATH = "/mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv"

# MLflow API endpoint (inside cluster)
# Always use external URL; the internal one (http://mlflow-s3.rationai-mlflow) returns 500 errors
MLFLOW_API = "https://mlflow-s3.rationai.cloud.trusted.e-infra.cz"


def artifact_path(uri: str) -> str:
    """mlflow-artifacts:/3/<run>/artifacts/<path> -> API path for GET.
    
    The URI already contains /artifacts/, so we extract <run>/<path> and
    the download function will add the API prefix.
    """
    # uri = mlflow-artifacts:/3/<run>/artifacts/<path>
    # We want: <run>/artifacts/<path> for the API call
    # Remove 'mlflow-artifacts:/3/' prefix
    if uri.startswith("mlflow-artifacts:/"):
        uri = uri[len("mlflow-artifacts:/"):]  # now: '3/<run>/artifacts/<path>'
    parts = uri.split("/", 1)  # ['3', '<run>/artifacts/<path>']
    return parts[1] if len(parts) > 1 else uri


def list_artifacts(uri: str) -> list[str]:
    """List artifact paths under a URI directory."""
    run_id = uri.split("/")[3]
    artifact_root = "/".join(uri.split("/")[4:])
    url = f"{MLFLOW_API}/api/2.0/mlflow/artifacts/list"
    r = requests.get(url, params={"run_id": run_id, "path": artifact_root})
    r.raise_for_status()
    return [e["path"] for e in r.json().get("files", [])]


def download_artifact(uri: str, local_path: Path) -> None:
    """Download a single artifact file from MLflow."""
    api_path = artifact_path(uri)
    url = f"{MLFLOW_API}/api/2.0/mlflow-artifacts/artifacts/{api_path}"
    r = requests.get(url, stream=True)
    r.raise_for_status()
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with open(local_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)


def load_slide_hash_map() -> dict[str, str]:
    """Load slides.parquet and build basename(path, '.mrxs') -> id (hash) mapping."""
    local = Path("/tmp/l2_slides.parquet")
    if not local.exists():
        download_artifact(f"{SCORE_TABLE_URI}/slides.parquet", local)
    slides = pq.read_table(local).to_pandas()
    # basename of path without .mrxs = accession-slide (e.g., 2024_02851-1)
    slides["key"] = slides["path"].str.replace(".mrxs", "").str.split("/").str[-1]
    return dict(zip(slides["key"], slides["id"]))


def load_scores_table() -> pd.DataFrame:
    """Load tiles.parquet (16.2M rows, 67 MB) with slide_id (hash), x, y, cancer_overlap."""
    local = Path("/tmp/l2_tiles.parquet")
    if not local.exists():
        download_artifact(f"{SCORE_TABLE_URI}/tiles.parquet", local)
    return pq.read_table(local, columns=["slide_id", "x", "y", "cancer_overlap"]).to_pandas()


def prepare_slide(slide_id: str, embed_uri: str, out_dir: Path, hash_to_scores: dict) -> bool:
    """Download one slide's embed parquet, join scores, write output."""
    out_path = out_dir / f"{slide_id}.parquet"
    if out_path.exists():
        print(f"[SKIP] {slide_id} (already exists)")
        return True

    # download embed parquet
    embed_uri_full = f"{embed_uri}/{slide_id}.parquet"
    embed_local = out_dir / f"{slide_id}_embed.parquet"
    try:
        download_artifact(embed_uri_full, embed_local)
    except Exception as e:
        print(f"[WARN] {slide_id}: download failed: {e}")
        return False

    # load embed
    embed_table = pq.read_table(embed_local)
    if sorted(embed_table.column_names) != ["embedding", "x", "y"]:
        print(f"[WARN] {slide_id}: unexpected embed schema {embed_table.column_names}")
        return False

    # find slide hash (from slides.parquet mapping)
    slide_hash = hash_to_scores.get(slide_id)
    if not slide_hash:
        print(f"[WARN] {slide_id}: not found in slides.parquet hash map")
        return False

    # load scores for this slide
    scores_df = hash_to_scores[slide_hash]
    if scores_df is None:
        print(f"[WARN] {slide_id}: no scores found for hash {slide_hash}")
        return False

    # join on (x, y)
    embed_df = embed_table.to_pandas()
    merged = embed_df.merge(scores_df[["x", "y", "cancer_overlap"]], on=["x", "y"], how="left")
    if merged["cancer_overlap"].isna().any():
        n_missing = merged["cancer_overlap"].isna().sum()
        print(f"[WARN] {slide_id}: {n_missing} tiles missing cancer_overlap score")

    # write output (x, y, embedding, score)
    out_table = pa.table(
        {
            "x": merged["x"],
            "y": merged["y"],
            "embedding": merged["embedding"],
            "score": merged["cancer_overlap"].fillna(0.0),
        }
    )
    pq.write_table(out_table, out_path)
    print(f"[OK] {slide_id}: {len(merged)} tiles")
    return True


def self_test(tmp_dir: Path) -> int:
    """Smoke test: download one val slide, verify join."""
    out_dir = tmp_dir / "tiles"
    out_dir.mkdir()

    # load mappings
    print("[TEST] Loading slide hash map...")
    hash_map = load_slide_hash_map()
    print(f"[TEST] {len(hash_map)} slides in map")

    print("[TEST] Loading scores table...")
    scores_table = load_scores_table()
    print(f"[TEST] {len(scores_table)} tile rows")

    # group scores by slide_id (hash)
    hash_to_scores = {sid: grp[["x", "y", "cancer_overlap"]] for sid, grp in scores_table.groupby("slide_id")}
    print(f"[TEST] {len(hash_to_scores)} unique slide hashes in scores")

    # pick one val slide (small file)
    print("[TEST] Listing val embeddings...")
    val_files = list_artifacts(EMBED_VAL_URI)
    print(f"[TEST] {len(val_files)} val embed files")
    if not val_files:
        print("[TEST] FAIL: no val embeddings found")
        return 1

    # pick first slide that's in the hash map
    slide_id = None
    for f in val_files:
        sid = Path(f).stem  # e.g., 2024_02851-1
        if sid in hash_map:
            slide_id = sid
            break
    if not slide_id:
        print("[TEST] FAIL: no val slide found in hash map")
        return 1

    print(f"[TEST] Preparing slide {slide_id}...")
    ok = prepare_slide(slide_id, EMBED_VAL_URI, out_dir, hash_to_scores)
    if not ok:
        print("[TEST] FAIL: prepare_slide returned False")
        return 1

    # verify output
    out_path = out_dir / f"{slide_id}.parquet"
    if not out_path.exists():
        print("[TEST] FAIL: output parquet not created")
        return 1

    out_table = pq.read_table(out_path)
    if sorted(out_table.column_names) != ["embedding", "score", "x", "y"]:
        print(f"[TEST] FAIL: output schema {out_table.column_names}")
        return 1

    print(f"[TEST] PASS: {out_table.num_rows} tiles with correct schema")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="k_ladder.yaml (for paths)")
    parser.add_argument("--out", type=Path, help="output directory for tile parquets")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--limit", type=int, help="limit to first N slides (for testing)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as td:
            raise SystemExit(self_test(Path(td)))

    if not args.out:
        raise SystemExit("--out required (or use --self-test)")

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # load mappings
    print("[MAIN] Loading slide hash map...")
    hash_map = load_slide_hash_map()

    print("[MAIN] Loading scores table...")
    scores_table = load_scores_table()
    hash_to_scores = {sid: grp[["x", "y", "cancer_overlap"]] for sid, grp in scores_table.groupby("slide_id")}

    # load roster
    print("[MAIN] Loading roster...")
    roster = pd.read_csv(ROSTER_PATH)
    slides = roster[roster["split"] == args.split]["slide_id"].tolist()
    if args.limit:
        slides = slides[: args.limit]
    print(f"[MAIN] {len(slides)} {args.split} slides to process")

    embed_uri = EMBED_TRAIN_URI if args.split == "train" else EMBED_VAL_URI

    ok_count = 0
    for i, slide_id in enumerate(slides):
        print(f"[MAIN] {i+1}/{len(slides)}: {slide_id}")
        ok = prepare_slide(slide_id, embed_uri, out_dir, hash_to_scores)
        if ok:
            ok_count += 1

    print(f"[MAIN] Done: {ok_count}/{len(slides)} slides prepared")
    raise SystemExit(0 if ok_count == len(slides) else 1)


if __name__ == "__main__":
    import pyarrow as pa

    main()
