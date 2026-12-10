"""Submit CPU-only test job for pipeline components."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-cpu-test"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=4,  # Test with 4 CPUs
    memory="16Gi",  # Test with 16GB memory
    gpu=None,  # CPU only
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # Run CPU test
        "uv run python -m scripts.ml.test_cpu_pipeline",
    ],
)

print(f"CPU test job submitted: {JOB_NAME}")
print(f"Testing CPU pipeline components with 4 CPUs, 16GB memory")
print(f"No GPU required for this test")
