"""Submit the overnight MIL baseline sweep on local embeddings (3 runs).

Runs, in priority order, against the local Virchow2 embeddings at
/mnt/projects/mammaprint/embeddings4/mou_{2,3}_224 (no MLflow downloads):

  1. baseline_local_l2_attention — gated-attention MIL + MLP head (level-2)
  2. baseline_local_l3_attention — same architecture on level-3 (scale comparison)
  3. baseline_local_l2_mean      — mean-pool + linear head (reference)

Task: binary luminal A/B (BCE), best-checkpoint test eval after fit (test_after_fit).
Metrics + hyperparams go to MLflow (experiment "MammaPrint"); best checkpoints are
written to /mnt/projects/mammaprint/ml_baselines_20261211/<run>/ because job pods
are ephemeral.

Fail-loud: kube_jobs joins steps with ';' and never sets -e, so a crashed run can
otherwise report a masked "Complete". Each training step is a standalone command
followed by its own `touch` marker (NOT `cmd && touch` — a failing first command
in an AND-list does not trip set -e); the final `test -f` guards re-check all
markers, so any crash surfaces as Failed.
"""

from kube_jobs import storage, submit_job

# Requires the kube_jobs source at ~/Documents/rationAI/kube-jobs (its resolve_gpu
# knows the cluster's mig-2g.24gb slice; the username is derived from the k8s API
# and appended to the job name automatically).
JOB_NAME = "ml-baselines-local"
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
        # Smoke checks: fail in seconds if the shared storage isn't what we expect,
        # instead of hours into training.
        f"test -d {EMB}/mou_2_224",
        f"test -d {EMB}/mou_3_224",
        "test -f /mnt/projects/mammaprint/data_mapping.csv",
        # Run 1 (most important): attention-MIL on level-2.
        "uv run -m ml.train +experiment=ml/baseline_local_l2_attention",
        "touch .done_l2_attn",
        # Run 2: scale comparison on level-3.
        "uv run -m ml.train +experiment=ml/baseline_local_l3_attention",
        "touch .done_l3_attn",
        # Run 3: simple mean-pool reference.
        "uv run -m ml.train +experiment=ml/baseline_local_l2_mean",
        "touch .done_l2_mean",
        # Do not trust the job status alone: re-check every marker, then show what
        # landed on shared storage (informational last step).
        "test -f .done_l2_attn",
        "test -f .done_l3_attn",
        "test -f .done_l2_mean",
        f"find {OUT_ROOT} -maxdepth 2 | sort",
    ],
)

print(f"Job {JOB_NAME} submitted (gpu=mig-2g.24gb)")
print("Runs (priority order): l2_attention -> l3_attention -> l2_mean")
print(f"Metrics: MLflow experiment 'MammaPrint'")
print(f"Checkpoints: {OUT_ROOT}/<run>/")