"""Submit K-ladder job that downloads scores table first."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-with-scores"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=32,  # lots of cores for parallelism
    memory="64Gi",
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # Download scores table from MLflow
        "uv run python -c \"import mlflow; from pathlib import Path; import shutil; out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); out.mkdir(parents=True, exist_ok=True); local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; print('Scores downloaded')\"",
        # Create symlink for compatibility
        "ln -sf /mnt/projects/mammaprint/k_ladder_tiles_val /mnt/projects/mammaprint/k_ladder_tiles",
        # Run the experiment (use train tiles, not val)
        "uv run python -m scripts.ml.run_k_ladder --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles_train --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_results",
        "cat /mnt/projects/mammaprint/k_ladder_results/results.csv",
    ],
)

print(f"Job submitted: {JOB_NAME}")
