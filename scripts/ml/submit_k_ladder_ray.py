"""Submit K-ladder Ray job with GPU."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-ray"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=4,
    memory="32Gi",
    gpu="mig-1g.10gb",  # MIG 10GB profile
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        "uv pip install ray[cvt] cuml-cu12",  # Ray with CUDA + cuML
        # Run Ray experiment
        "uv run python -m scripts.ml.run_k_ladder_ray --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles --out /mnt/projects/mammaprint/k_ladder_ray_results",
        "cat /mnt/projects/mammaprint/k_ladder_ray_results/results.csv",
    ],
)

print(f"Job submitted: {JOB_NAME}")
