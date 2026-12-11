"""Submit the H-optimus-1 cancer-vs-tissue masking ablation.

The paper's stack (H1 + L1 + mean pool + ridge, E503: val AUROC 0.8514) needs
its mask ablation on the same stack: the k-ladder v5 paired test on Virchow2
showed a cancer>tissue trend at n=304 val slides, and the colleague's 1512-run
Virchow2 sweep made the same direction significant. This job runs the contrast
on H1 itself from the published tile artifacts of runs 859fac20 (cancer) and
76d6501d (tissue).

run_mask_ablation_h1.py caches per-slide means under --workdir, so a crashed
job can be resubmitted and skips straight to the fit. The summary.json guard
makes a mid-chain crash show up as Failed, never as a masked Complete.
"""

from kube_jobs import storage, submit_job

WORKDIR = "/mnt/projects/mammaprint/mask_ablation_h1"

submit_job(
    job_name="mask-ablation-h1-v1",
    public=False,
    cpu=8,
    memory="32Gi",
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        # kube_jobs joins steps with ';' without -e; a crash must fail the job loudly.
        "set -e",
        "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
        "cd workdir",
        "uv sync --frozen",
        f"uv run python -m scripts.ml.run_mask_ablation_h1 --workdir {WORKDIR}",
        f"test -f {WORKDIR}/results/summary.json",
        f"cat {WORKDIR}/results/summary.json",
    ],
)
print(f"Submitted mask-ablation-h1-v1 -> {WORKDIR}/results")