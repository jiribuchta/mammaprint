"""Submit ultra-optimized K-ladder job v3 with fixed merge and config loading."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-ultra-v3"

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
        # Run ultra-optimized version with fixed merge and config
        "uv run python -m scripts.ml.run_k_ladder_optimized --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles_train --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_results_ultra_v3",
        "cat /mnt/projects/mammaprint/k_ladder_results_ultra_v3/results.csv",
        "cat /mnt/projects/mammaprint/k_ladder_results_ultra_v3/summary.json",
    ],
)

print(f"Job submitted: {JOB_NAME}")
print(f"Ultra-optimizations v3:")
print(f"  - Chunked parallel loading (8 workers)")
print(f"  - Memory mapping for large parquet files")
print(f"  - Fixed spatial joins (regular merge instead of merge_asof)")
print(f"  - Fixed config loading (extract experiment section)")
print(f"  - Lazy arm building")
print(f"  - Arm caching to disk")
print(f"  - Checkpointing (resume from last completed arm)")
print(f"  - Batching (4 arms at a time)")
print(f"")
print(f"Should use all 8 CPU cores efficiently!")
print(f"Cache location: /mnt/projects/mammaprint/k_ladder_results_ultra_v3/arms_cache/")
