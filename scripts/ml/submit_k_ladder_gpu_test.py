"""Submit test job for CPU-GPU pipeline."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-gpu-test"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=2,  # Small test
    memory="8Gi",  # Small test
    gpu="mig-1g.10gb",  # Test GPU (smallest MIG)
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # Run test
        "uv run python -m scripts.ml.test_gpu_pipeline",
    ],
)

print(f"Test job submitted: {JOB_NAME}")
print(f"Small test with 2 CPUs, 8GB memory, 1 GPU")
print(f"Will test pipeline components before main job")
