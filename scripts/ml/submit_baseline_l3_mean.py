"""Submit the l3+mean grid-completion baseline (single run).

Fills the missing cell of the scale x aggregator 2x2: mean pooling + linear head
on local level-3 (mou_3_224) Virchow2 embeddings, binary luminal A/B (BCE).
Twins baseline_local_l2_mean so l2-vs-l3 at fixed mean-pool mirrors the attention
pair. Metrics to MLflow experiment "MammaPrint"; best checkpoint under
/mnt/projects/mammaprint/ml_baselines_20261211/l3_mean/ (pods are ephemeral).

Fail-loud: set -e plus a final `test -f` marker guard, so a crash reports Failed
(kube-jobs otherwise masks failures; see project memory).
"""

from kube_jobs import storage, submit_job

JOB_NAME = "ml-baseline-l3-mean"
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
        f"test -d {EMB}/mou_3_224",
        "test -f /mnt/projects/mammaprint/data_mapping.csv",
        "uv run -m ml.train +experiment=ml/baseline_local_l3_mean",
        "touch .done_l3_mean",
        "test -f .done_l3_mean",
        f"find {OUT_ROOT} -maxdepth 2 | sort",
    ],
)

print(f"Job {JOB_NAME} submitted (gpu=mig-2g.24gb)")
print("Run: baseline_local_l3_mean (mean-pool + linear, level-3)")
print(f"Checkpoints: {OUT_ROOT}/l3_mean/")