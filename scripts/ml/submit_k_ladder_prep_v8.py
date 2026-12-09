"""Submit K-ladder prep with inline script fix."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-prep-v8"

# Inline the fixed artifact_path function
FIXED_SCRIPT = '''
"""Prepare K-ladder tile parquets by downloading embeddings and joining scores."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import yaml

SCORE_TABLE_URI = "mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask"
EMBED_TRAIN_URI = "mlflow-artifacts:/3/b88229631c214c8e8d1161ce5f2ef23b/artifacts/l2_cancer_mask_5_embed_train"
EMBED_VAL_URI = "mlflow-artifacts:/3/d47d498ad0524ad2b14a140779a66e4f/artifacts/l2_cancer_mask_5_embed_val"
ROSTER_PATH = "/mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv"
MLFLOW_API = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-s3.rationai-mlflow")


def artifact_path(uri: str) -> str:
    """FIXED: mlflow-artifacts:/3/<run>/artifacts/<path> -> <run>/artifacts/<path>."""
    # Remove 'mlflow-artifacts:/' prefix, then split off the experiment ID
    if uri.startswith("mlflow-artifacts:/"):
        uri = uri[len("mlflow-artifacts:/"):]  # now: '3/<run>/artifacts/<path>'
    parts = uri.split("/", 1)  # ['3', '<run>/artifacts/<path>']
    return parts[1] if len(parts) > 1 else uri


def download_artifact(uri: str, local_path: Path) -> None:
    """Download a single artifact file from MLflow."""
    api_path = artifact_path(uri)
    url = f"{MLFLOW_API}/api/2.0/mlflow-artifacts/artifacts/{api_path}"
    print(f"[DEBUG] Downloading from: {url}")
    r = requests.get(url, stream=True)
    r.raise_for_status()
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with open(local_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    
    print(f"[MAIN] Testing artifact_path fix...")
    test_uri = f"{SCORE_TABLE_URI}/slides.parquet"
    print(f"[MAIN] URI: {test_uri}")
    print(f"[MAIN] api_path: {artifact_path(test_uri)}")
    
    # Try to download
    local = Path("/tmp/test_slides.parquet")
    try:
        download_artifact(test_uri, local)
        print(f"[MAIN] SUCCESS: Downloaded {local}")
    except Exception as e:
        print(f"[MAIN] FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
'''

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=1,
    memory="2Gi",
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "mkdir -p /tmp/test_script",
        f"cat > /tmp/test_script/test.py <<'PYSCRIPT'\n{FIXED_SCRIPT}\nPYSCRIPT",
        "uv sync --frozen",
        "uv run python /tmp/test_script/test.py --split val --out /tmp/out",
    ],
)

print(f"Job submitted: {JOB_NAME}")
