"""Submit Ray-based K-ladder experiment."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-ray-v2"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=8,
    memory="64Gi",  # Ray is more memory efficient
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # Download scores
        "uv run python -c \"import mlflow; from pathlib import Path; import shutil; out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); out.mkdir(parents=True, exist_ok=True); local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; print('Scores downloaded')\"",
        # Run Ray experiment
        "uv run python -m scripts.ml.run_k_ladder_ray --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles_train --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_results_ray",
        "cat /mnt/projects/mammaprint/k_ladder_results_ray/ray_results.json",
    ],
)

print(f"Job submitted: {JOB_NAME}")
print(f"Ray-based approach:")
print(f"  - Distributed data loading across Ray actors")
print(f"  - Efficient object store for data sharing")
print(f"  - More robust than multiprocessing")
print(f"  - Better memory management")
print(f"")
print(f"Should handle the large dataset more efficiently!")
print(f"Results: /mnt/projects/mammaprint/k_ladder_results_ray/ray_results.json")
