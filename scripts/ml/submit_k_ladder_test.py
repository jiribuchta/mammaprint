"""Submit quick test job for optimized K-ladder."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-test"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=8,  # smaller test
    memory="16Gi",
    gpu=None,
    storage=[storage.secure.DATA],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        "uv run python scripts/ml/test_parallel_k_ladder.py",
    ],
)

print(f"Job submitted: {JOB_NAME}")
