"""Submit the K-ladder tile preparation job to the cluster.

This job:
1. Downloads tile embeddings from MLflow (118 GB train, 24 GB val)
2. Joins cancer_overlap scores from the tile table
3. Writes per-slide parquets with (x, y, embedding, score) for run_k_ladder.py

Run from the mammaprint repo root:
    python scripts/ml/submit_k_ladder_prep.py

Monitor with:
    job logs <job-name>-jiri_buchta
"""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-prep"

# Memory: each slide parquet is ~50-200 MB; we process one at a time, but need
# headroom for the 16.2M-row scores table (67 MB in memory ~500 MB) + pandas overhead.
MEMORY = "16Gi"
CPU = 4  # download + join is I/O-bound, 4 cores enough

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=CPU,
    memory=MEMORY,
    gpu=None,  # CPU-only job
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        # clone the repo
        "git clone https://github.com/RationAI/mammaprint.git workdir",
        "cd workdir",
        "git checkout main",
        # install deps (uv sync needs pyproject.toml; fallback to pip if missing)
        "uv sync --frozen || pip install -e .",
        # run the prep step
        # train side is 118 GB (~1429 slides), val is 24 GB (~305 slides)
        # output to /mnt/projects so it persists after the job
        "python -m scripts.ml.prepare_k_ladder_tiles --split train --out /mnt/projects/mammaprint/k_ladder_tiles_train",
        "python -m scripts.ml.prepare_k_ladder_tiles --split val --out /mnt/projects/mammaprint/k_ladder_tiles_val",
        # quick sanity check
        "ls -lh /mnt/projects/mammaprint/k_ladder_tiles_train | head",
        "ls -lh /mnt/projects/mammaprint/k_ladder_tiles_val | head",
    ],
)

print(f"Job submitted: {JOB_NAME}")
print(f"Monitor with: job logs {JOB_NAME}-jiri_buchta")
