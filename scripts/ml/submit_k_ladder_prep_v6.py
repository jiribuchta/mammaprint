"""Submit K-ladder prep v6 with debug output."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-prep-v6"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=4,
    memory="16Gi",
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone https://github.com/RationAI/mammaprint.git workdir",
        "cd workdir",
        "cp -r /mnt/projects/mammaprint/k_ladder/scripts/ml scripts/",
        "cp -r /mnt/projects/mammaprint/k_ladder/configs/experiment configs/",
        # DEBUG: print the artifact_path function to verify we have the fix
        "grep -A10 'def artifact_path' scripts/ml/prepare_k_ladder_tiles.py",
        "uv sync --frozen",
        "uv run python -m scripts.ml.prepare_k_ladder_tiles --split val --out /mnt/projects/mammaprint/k_ladder_tiles_val --limit 5",
    ],
)

print(f"Job submitted: {JOB_NAME}")
