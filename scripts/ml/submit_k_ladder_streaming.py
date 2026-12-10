"""Submit the streaming K-ladder experiment (runs alongside the Ray job).

Streams tile archives slide-by-slide: peak RAM is the scores table + arm means
(a few GB), so it needs far less memory than the Ray object-store approach.
"""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-streaming"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=8,
    memory="24Gi",
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # Download scores
        "uv run python -c \"import mlflow; from pathlib import Path; import shutil; out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); out.mkdir(parents=True, exist_ok=True); local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; print('Scores downloaded')\"",
        # Run streaming experiment (writes to its own results dir, safe to run in parallel)
        "uv run python -m scripts.ml.run_k_ladder_streaming --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles_train /mnt/projects/mammaprint/k_ladder_tiles_val --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_results_streaming --workers 8",
        "cat /mnt/projects/mammaprint/k_ladder_results_streaming/summary.json",
    ],
)

print(f"Job {JOB_NAME} submitted")
print("Streaming approach: one slide at a time, no object store, no spilling")
print("Results: /mnt/projects/mammaprint/k_ladder_results_streaming/")