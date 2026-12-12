"""Submit the full-cohort 5-fold CV masking contrast (pre-registration lever E).

Frozen 2026-12-12 in PREREGISTRATION_cv_reporting.md: 5-fold slide-level CV
over the 2040 paired slides, heads fit per fold on fold-train only, delta
AUROC (cancer - tissue) with paired bootstrap over slides. Run on CPU: the
heads are closed-form ridge / logistic C=1 on cached per-slide means. The
Virchow2 caches (~484 GB of NFS parquets) are read in an 8-worker process
pool with a numpy-native per-slide mean and cached to npz, so the read is
I/O-bound (minutes) instead of the old sequential `.tolist()` path (hours).
The H1 train/val means cache from mask-ablation-h1-v1 is reused.

kube_jobs joins steps with ';' without -e; a crash must fail the job loudly,
so the script starts with set -e and guards on summary.json before the final
cat. Resubmission is safe: both means caches (H1 per-split and Virchow2
per-arm npz) are hit on rerun.
"""

from kube_jobs import storage, submit_job

WORKDIR = "/mnt/projects/mammaprint/mask_cv"
H1_CACHE = "/mnt/projects/mammaprint/mask_ablation_h1/means"
V2_CACHE = "/mnt/projects/mammaprint/mask_cv/means"

submit_job(
    job_name="mask-cv-v2",
    public=False,
    cpu=8,
    memory="32Gi",
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "set -e",
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        f"uv run python -m scripts.ml.run_masking_cv --means-cache {H1_CACHE} "
        f"--v2-means-cache {V2_CACHE} --out {WORKDIR}/results",
        f"test -f {WORKDIR}/results/summary.json",
        f"cat {WORKDIR}/results/summary.json",
    ],
)
print(f"Submitted mask-cv-v2 -> {WORKDIR}/results")
