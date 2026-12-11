"""Submit the streaming K-ladder experiment (v5: verified feature sources).

v4 completed cleanly but both heads stayed near chance (parent val AUC 0.525
ridge / 0.550 logistic): the k_ladder_tiles_train/val archives carry a broken
embedding set. v5 streams the full-coverage caches under
/mnt/projects/mammaprint/embeddings/ instead (2042 slides = 1428 train + 304
val; schema x, y, embedding[2560]; l2 grid has 100% (x,y) overlap with the
score table):

  - cancer run: embeddings/l2_cancer_mask_embed  (top-K cancer / parent)
  - tissue run: embeddings/l2_tissue_embed       (random-K tissue control / parent)

A fresh OUT dir per run is mandatory: the checkpoint run_key does not
fingerprint the tile source, so reusing v4's OUT would silently replay v4's
stale means.

GATE PASSED 2026-12-11: cache signal probe (60 train / 40 val, ridge on
per-slide means) gives Spearman 0.60 / binned AUC 0.87 on
l2_cancer_mask_embed — the caches carry the index; v4's null was the
broken k_ladder_tiles archives, not the data.

Unchanged from v3/v4: labels joined from slides.parquet before streaming,
per-slide arm-mean + per-arm prediction checkpoints, `set -e` plus explicit
results.csv/summary.json guards so a crash shows up as Failed, never as a
masked Complete.
"""

from kube_jobs import storage, submit_job

SCORES_DL = (
    "uv run python -c \"import mlflow; from pathlib import Path; import shutil; "
    "out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); "
    "out.mkdir(parents=True, exist_ok=True); "
    "local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); "
    "shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); "
    "shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; "
    "print('Scores downloaded')\""
)

EMB = "/mnt/projects/mammaprint/embeddings"


def stream_run(tag: str, tiles_dir: str) -> None:
    job_name = f"k-ladder-stream-v5-{tag}"
    out = f"/mnt/projects/mammaprint/k_ladder_results_v5_{tag}"
    submit_job(
        job_name=job_name,
        public=False,
        cpu=8,
        memory="24Gi",
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
        script=[
            # Fail loud: kube_jobs joins the steps with ';' and does not set -e itself,
            # so without this a mid-chain crash can still end in a masked "Complete".
            "set -e",
            "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
            "cd workdir",
            "uv sync --frozen",
            # Download scores (idempotent; cluster-side copy of the MLflow artifacts)
            SCORES_DL,
            # Run streaming experiment (checkpointed; safe to resubmit after a crash)
            f"uv run python -m scripts.ml.run_k_ladder_streaming --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles {tiles_dir} --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out {out} --workers 8",
            # Do not trust the job status alone: require the actual outputs to exist
            f"test -f {out}/results.csv",
            f"test -f {out}/summary.json",
            f"cat {out}/summary.json",
        ],
    )
    print(f"Submitted {job_name}: tiles={tiles_dir} -> {out}")


if __name__ == "__main__":
    import sys

    arms = {"cancer": f"{EMB}/l2_cancer_mask_embed", "tissue": f"{EMB}/l2_tissue_embed"}
    selected = sys.argv[1:] or list(arms)
    for arm in selected:
        stream_run(arm, arms[arm])
    print(f"K-ladder v5: {', '.join(selected)} streaming run(s) on the verified embeddings caches")