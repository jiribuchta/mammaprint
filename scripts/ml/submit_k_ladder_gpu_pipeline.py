"""Submit K-ladder job with CPU-GPU pipeline architecture."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-gpu-pipeline"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=8,
    memory="64Gi",  # Less memory needed with streaming
    gpu="nvidia.com/mig-1g.5gb",  # Use smallest GPU
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # Download scores
        "uv run python -c \"import mlflow; from pathlib import Path; import shutil; out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); out.mkdir(parents=True, exist_ok=True); local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; print('Scores downloaded')\"",
        # Run CPU-GPU pipeline
        "uv run python -m scripts.ml.run_k_ladder_gpu_pipeline --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles_train --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_results_gpu_pipeline",
        "cat /mnt/projects/mammaprint/k_ladder_results_gpu_pipeline/results.csv",
        "cat /mnt/projects/mammaprint/k_ladder_results_gpu_pipeline/summary.json",
    ],
)

print(f"Job submitted: {JOB_NAME}")
print(f"Architecture:")
print(f"  - 8 CPU workers: Load and prepare data in parallel")
print(f"  - 1 GPU worker: Train models on prepared data")
print(f"  - Queue: Buffer data between CPU and GPU")
print(f"")
print(f"Benefits:")
print(f"  - CPU workers saturate all 8 cores")
print(f"  - GPU stays busy with model training")
print(f"  - Memory efficient: only queue buffer in memory")
print(f"  - Uses smallest GPU (1g.5gb)")
print(f"")
print(f"Output: /mnt/projects/mammaprint/k_ladder_results_gpu_pipeline/")
