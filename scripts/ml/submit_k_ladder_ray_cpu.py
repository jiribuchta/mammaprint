"""Submit K-ladder experiment with Ray (CPU only, no GPU dependencies)."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-ray-cpu"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=32,  # lots of cores for Ray parallelism
    memory="64Gi",
    gpu=None,  # no GPU, just CPU parallelism
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        "uv pip install ray",  # just Ray, no CUDA deps
        # Run Ray experiment (will be updated to use Ray)
        "uv run python -m scripts.ml.run_k_ladder --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles --out /mnt/projects/mammaprint/k_ladder_ray_results || echo 'Need to update script to use Ray'",
        "cat /mnt/projects/mammaprint/k_ladder_ray_results/results.csv 2>/dev/null || echo 'No results yet'",
    ],
)

print(f"Job submitted: {JOB_NAME}")
