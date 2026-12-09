"""Submit the K-ladder prep job with proper dependency installation."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-prep-v5"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=4,
    memory="16Gi",
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        # clone repo
        "git clone https://github.com/RationAI/mammaprint.git workdir",
        "cd workdir",
        # copy the k_ladder scripts from the PVC (we can't push to GitHub)
        "cp -r /mnt/projects/mammaprint/k_ladder/scripts/ml scripts/",
        "cp -r /mnt/projects/mammaprint/k_ladder/configs/experiment configs/",
        # install deps (uv sync installs from pyproject.toml)
        "uv sync --frozen",
        # run prep step (use uv run to activate the venv)
        "uv run python -m scripts.ml.prepare_k_ladder_tiles --split val --out /mnt/projects/mammaprint/k_ladder_tiles_val --limit 5",
        "uv run python -m scripts.ml.prepare_k_ladder_tiles --split train --out /mnt/projects/mammaprint/k_ladder_tiles_train",
        # sanity check
        "ls -lh /mnt/projects/mammaprint/k_ladder_tiles_val | head",
        "ls -lh /mnt/projects/mammaprint/k_ladder_tiles_train | head",
    ],
)

print(f"Job submitted: {JOB_NAME}")
