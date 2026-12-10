"""Submit optimized K-ladder job with parallel loading and caching."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-optimized"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=8,
    memory="128Gi",
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # Download scores
        "uv run python -c \"import mlflow; from pathlib import Path; import shutil; out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); out.mkdir(parents=True, exist_ok=True); local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; print('Scores downloaded')\"",
        # Run optimized version with caching
        "uv run python -m scripts.ml.run_k_ladder_optimized --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles_train --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_results_optimized",
        "cat /mnt/projects/mammaprint/k_ladder_results_optimized/results.csv",
        "cat /mnt/projects/mammaprint/k_ladder_results_optimized/summary.json",
    ],
)

print(f"Job submitted: {JOB_NAME}")
print(f"Optimizations:")
print(f"  - Parallel loading (8 workers)")
print(f"  - Lazy arm building")
print(f"  - Arm caching to disk")
print(f"  - Checkpointing (resume from last completed arm)")
print(f"  - Batching (4 arms at a time)")
print(f"")
print(f"If it crashes, rerun with --use-cache to load from cached arms")
print(f"Cache location: /mnt/projects/mammaprint/k_ladder_results_optimized/arms_cache/")
