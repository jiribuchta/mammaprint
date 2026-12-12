"""Submit the full-cohort 5-fold CV masking contrast (pre-registration lever E).

Frozen 2026-12-12 in PREREGISTRATION_cv_reporting.md: 5-fold slide-level CV
over the 2040 paired slides, heads fit per fold on fold-train only, delta
AUROC (cancer - tissue) with paired bootstrap over slides. Run on CPU: the
heads are closed-form ridge / logistic C=1 on cached per-slide means, so the
job is minutes of arithmetic plus the H1 test-split artifact download (the
train/val means cache from mask-ablation-h1-v1 is reused).

kube_jobs joins steps with ';' without -e; a crash must fail the job loudly,
so the script starts with set -e and guards on summary.json before the final
cat. Resubmission is safe: h1_arm_means skips splits already in the means
cache.
"""

from kube_jobs import storage, submit_job

WORKDIR = "/mnt/projects/mammaprint/mask_cv"
CACHE = "/mnt/projects/mammaprint/mask_ablation_h1/means"

submit_job(
    job_name="mask-cv-v1",
    public=False,
    cpu=8,
    memory="32Gi",
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "set -e",
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        f"uv run python -m scripts.ml.run_masking_cv --means-cache {CACHE} --out {WORKDIR}/results",
        f"test -f {WORKDIR}/results/summary.json",
        f"cat {WORKDIR}/results/summary.json",
    ],
)
print(f"Submitted mask-cv-v1 -> {WORKDIR}/results")
