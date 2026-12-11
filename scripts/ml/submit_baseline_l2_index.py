"""Submit the index-regression target-lever probe (single run).

baseline_local_l2_index: identical backbone to the completed baseline_local_l2_mean
(identity -> mean -> linear, local level-2 Virchow2 embeddings) but regression of the
continuous MammaPrint index (MSE) instead of luminal A/B (BCE). Compares against the
classification result (test AUROC 0.811) to isolate the target lever.

Metrics to MLflow experiment "MammaPrint"; best checkpoint under
/mnt/projects/mammaprint/ml_baselines_20261211/l2_index/ (pods are ephemeral).

Fail-loud: set -e plus a final `test -f` marker guard (kube-jobs masks failures).
"""

from kube_jobs import storage, submit_job

JOB_NAME = "ml-baseline-l2-index"
OUT_ROOT = "/mnt/projects/mammaprint/ml_baselines_20261211"
EMB = "/mnt/projects/mammaprint/embeddings4"

submit_job(
    job_name=JOB_NAME,
    public=False,
    cpu=8,
    memory="24Gi",
    gpu="mig-2g.24gb",  # the only free slice on the cluster
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "set -e",
        "git clone --depth 1 -b feat/modeling https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        f"test -d {EMB}/mou_2_224",
        "test -f /mnt/projects/mammaprint/data_mapping.csv",
        "uv run -m ml.train +experiment=ml/baseline_local_l2_index",
        "touch .done_l2_index",
        "test -f .done_l2_index",
    ],
)

print(f"Job {JOB_NAME}-jiribuchta submitted (gpu=mig-2g.24gb)")
print("Run: baseline_local_l2_index (mean-pool + linear, MSE on index)")
print(f"Checkpoints: {OUT_ROOT}/l2_index/")