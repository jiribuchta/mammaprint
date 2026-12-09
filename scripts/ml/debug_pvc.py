"""Submit a debug job to check PVC contents."""

from kube_jobs import storage, submit_job

submit_job(
    job_name="debug-pvc-check",
    public=False,
    cpu=1,
    memory="1Gi",
    gpu=None,
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
    script=[
        "ls -lah /mnt/projects/mammaprint/k_ladder/scripts/ml/",
        "head -70 /mnt/projects/mammaprint/k_ladder/scripts/ml/prepare_k_ladder_tiles.py | tail -20",
        "grep -A8 'def artifact_path' /mnt/projects/mammaprint/k_ladder/scripts/ml/prepare_k_ladder_tiles.py",
    ],
)

print("Debug job submitted: debug-pvc-check")
