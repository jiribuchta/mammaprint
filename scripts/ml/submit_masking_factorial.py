"""Submit the masking factorial (A/B/C + K-sweep) as one CPU job.

One streaming pass over BOTH l2 caches (l2_cancer_mask_embed + l2_tissue_embed)
builds every factorial arm per slide; evaluate() fits the mean-probe heads and
the script writes a McNemar table for the paired arms. See
run_masking_factorial.py for the arm definitions and the l2/mean-probe
deviations from HYPOTHESIS_tile_selection.md.

Fails loudly like the other submitters: set -e, and the job only succeeds if
results.csv AND factorial_mcnemar.csv exist.
"""

from kube_jobs import storage, submit_job

EMB = "/mnt/projects/mammaprint/embeddings"
OUT = "/mnt/projects/mammaprint/mask_factorial_v1"

DOWNLOAD_SCORES = (
    "uv run python -c \"import mlflow; from pathlib import Path; import shutil; "
    "out=Path('/mnt/projects/mammaprint/mou_2_224_cancer_mask'); "
    "out.mkdir(parents=True, exist_ok=True); "
    "local=mlflow.artifacts.download_artifacts('mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask'); "
    "shutil.copy2(local if Path(local).is_file() else Path(local)/'tiles.parquet', out/'tiles.parquet'); "
    "shutil.copy2(Path(local)/'slides.parquet', out/'slides.parquet') if Path(local).is_dir() else None; "
    "print('Scores downloaded')\""
)


def main() -> None:
    submit_job(
        job_name="mask-factorial-v1",
        public=False,
        cpu=8,
        memory="32Gi",
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
        script=[
            "set -e",
            "git clone --depth 1 -b feat/k-ladder-experiment https://github.com/jiribuchta/mammaprint.git workdir",
            "cd workdir",
            "uv sync --frozen",
            DOWNLOAD_SCORES,
            "uv run python -m scripts.ml.run_masking_factorial "
            f"--roster /mnt/projects/mammaprint/magnification-mask-screen/20261204/report/roster.csv "
            f"--cancer {EMB}/l2_cancer_mask_embed "
            f"--tissue {EMB}/l2_tissue_embed "
            f"--scores /mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet "
            f"--out {OUT} --workers 8",
            f"test -f {OUT}/results.csv",
            f"test -f {OUT}/factorial_mcnemar.csv",
            f"cat {OUT}/summary.json",
        ],
    )
    print(f"masking factorial submitted -> {OUT}")


if __name__ == "__main__":
    main()