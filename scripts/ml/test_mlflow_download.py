"""Test if mlflow.artifacts.download_artifacts works in a job."""

from kube_jobs import storage, submit_job

JOB_NAME = "test-mlflow-download"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=1,
    memory="2Gi",
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        "uv run python -c 'import mlflow; result = mlflow.artifacts.download_artifacts(\"mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask/slides.parquet\"); print(f\"Downloaded to: {result}\")'",
        "find . -name slides.parquet -ls",
    ],
)

print(f"Job submitted: {JOB_NAME}")
