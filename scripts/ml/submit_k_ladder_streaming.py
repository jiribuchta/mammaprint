"""Submit the streaming K-ladder experiment (v4: per-head checkpoint keying).

v2 streamed for ~22 min, then crashed in evaluate() (KeyError: 'mammaprint_index' —
the roster carries no labels), but k8s reported "Complete" because kube_jobs joins
steps with ';' (no set -e) and the trailing cat masked the failure.

v3 completed all 25 ridge arms, then crashed entering the logistic head: the
checkpoint keyed completed arms and val predictions by arm label only, so with two
heads every arm already looked "done", the logistic CI block got an empty frame,
and evaluate() died with KeyError: 'arm'. Fixed by per-head keying (checkpoint
scheme 2); the v3 per-slide means cache is untouched and still reused — only the
fast fitting pass reruns from scratch.

v3:
  - labels are joined from slides.parquet BEFORE streaming (fails in seconds, not after 22 min)
  - per-slide arm-mean and per-arm prediction checkpoints: a resubmission resumes
    instead of repeating the streaming pass
  - `set -e` on every step + explicit results.csv/summary.json guards: a crash
    now shows up as Failed, never as a masked Complete

Streams tile archives slide-by-slide: peak RAM is the scores table + arm means
(a few GB), so it needs far less memory than the Ray object-store approach.
"""

from kube_jobs import storage, submit_job

JOB_NAME = "k-ladder-stream-v4"
OUT = "/mnt/projects/mammaprint/k_ladder_results_streaming"

submit_job(
    job_name=JOB_NAME,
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
        "uv run python -c \"import mlflow; from pathlib import Path; import shutil; out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); out.mkdir(parents=True, exist_ok=True); local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; print('Scores downloaded')\"",
        # Run streaming experiment (checkpointed; safe to resubmit after a crash)
        "uv run python -m scripts.ml.run_k_ladder_streaming --config configs/experiment/k_ladder.yaml --roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv --tiles /mnt/projects/mammaprint/k_ladder_tiles_train /mnt/projects/mammaprint/k_ladder_tiles_val --scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet --out /mnt/projects/mammaprint/k_ladder_results_streaming --workers 8",
        # Do not trust the job status alone: require the actual outputs to exist
        f"test -f {OUT}/results.csv",
        f"test -f {OUT}/summary.json",
        f"cat {OUT}/summary.json",
    ],
)

print(f"Job {JOB_NAME} submitted")
print("Streaming approach: one slide at a time, no object store, no spilling")
print(f"Results: {OUT}/")