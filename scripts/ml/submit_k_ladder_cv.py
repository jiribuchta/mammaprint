"""Submit the K-ladder (tile-count dose-response) under the lever-E CV protocol.

Frozen 2026-12-12 in PREREGISTRATION_k_ladder_cv.md: K in {100, 300, 1000,
3000}, top-K (cancer_overlap ranked) vs count-matched random-K (5 reps,
seed-42 lineage), on the 2040 lever-E cohort with the lever-E folds loaded
from its OOF npz (never re-drawn), heads ridge alpha=1 / logistic C=1,
paired bootstrap 2000 reps, Holm over the 16 H2 tests.

No parquet streaming: per-slide arm means are reused from the v5 checkpoint
(npz per slide), so the job is linear algebra + bootstrap only -- minutes,
not hours. The consistency gate (cancer parent ridge AUROC == lever E
virchow2/ridge cancer cell within 0.005) fails the run if the reused means
or the loaded folds are wrong.

kube_jobs joins steps with ';' without -e; a crash must fail the job loudly,
so the script starts with set -e and guards on the output files before the
final cat.
"""

from kube_jobs import storage, submit_job

WORKDIR = "/mnt/projects/mammaprint/k_ladder_cv"

submit_job(
    job_name="k-ladder-cv-v2",
    public=False,
    cpu=8,
    memory="16Gi",
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "set -e",
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        f"uv run python -m scripts.ml.run_k_ladder_cv --out {WORKDIR}/results",
        f"test -f {WORKDIR}/results/summary.json",
        f"test -f {WORKDIR}/results/results.csv",
        f"test -f {WORKDIR}/results/tests.csv",
        f"cat {WORKDIR}/results/summary.json",
    ],
)
print(f"Submitted k-ladder-cv-v2 -> {WORKDIR}/results")