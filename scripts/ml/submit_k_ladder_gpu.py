"""Submit K-ladder with GPU (smallest MIG profile)."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-gpu"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=4,  # less CPU needed with GPU
    memory="16Gi",
    gpu="mig-1g.5gb",  # smallest MIG profile
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # Set LD_LIBRARY_PATH for cuML
        "export LD_LIBRARY_PATH=$(python -c 'import site; print(\":\".join([f\"{s}/cuml/lib\" for s in site.getsitepackages()]))'):$LD_LIBRARY_PATH",
        # Download scores
        "uv run python -c \"import mlflow; from pathlib import Path; import shutil; out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); out.mkdir(parents=True, exist_ok=True); local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; print('Scores downloaded')\"",
        # Run with GPU (would need cuML version)
        "uv run python -m scripts.ml.run_k_ladder --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles_train --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_gpu_results",
        "cat /mnt/projects/mammaprint/k_ladder_gpu_results/results.csv",
    ],
)

print(f"Job submitted: {JOB_NAME}")
