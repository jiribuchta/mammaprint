"""Submit K-ladder experiment job."""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-experiment"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=8,  # more CPU for fitting multiple heads at multiple K values
    memory="32Gi",  # need to load all embeddings for the largest K
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        # run the K-ladder experiment
        "uv run python -m scripts.ml.run_k_ladder --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_results",
        # show results
        "cat /mnt/projects/mammaprint/k_ladder_results/summary.csv",
    ],
)

print(f"Job submitted: {JOB_NAME}")
