"""Read-only recon: dump the colleague's sweep runs from MLflow to find his val cohort.

Goal of the same-cohort eval (#1): identify the 304-slide validation cohort the
colleague's sweep used, so our best checkpoint can be scored on identical slides.
His HTML reports aggregate sweep results but do not expose slide IDs, so the
cohort definition must come from the sweep runs' params/tags in MLflow.

Prints every run in the experiment (name/status), then full params, tags and
metrics for every run whose name contains "sweep". Creates nothing, mutates nothing.
"""

import os

import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-s3.rationai-mlflow")
EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "MammaPrint")


def all_runs(client: MlflowClient, experiment_id: str) -> list:
    runs, token = [], None
    while True:
        page = client.search_runs(
            experiment_ids=[experiment_id], max_results=200, page_token=token
        )
        runs.extend(page)
        token = page.token
        if not token:
            break
    return runs


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        raise SystemExit(f"experiment {EXPERIMENT!r} not found at {TRACKING_URI}")
    runs = all_runs(client, exp.experiment_id)
    sweep = [r for r in runs if "sweep" in (r.info.run_name or "").lower()]
    print(f"experiment={EXPERIMENT} id={exp.experiment_id} total_runs={len(runs)} sweep_runs={len(sweep)}")

    print("\n=== all runs ===")
    for r in runs:
        name = r.info.run_name or r.data.tags.get("mlflow.runName", "?")
        marker = "SWEEP" if "sweep" in name.lower() else "     "
        print(f"{marker} {r.info.run_id} {r.info.status:10s} {name}")

    print("\n=== sweep run details (params / tags / metrics) ===")
    for r in sweep:
        print(f"\n--- {r.info.run_name} ({r.info.run_id}) ---")
        for k, v in sorted(r.data.params.items()):
            print(f"  param  {k} = {v}")
        for k, v in sorted(r.data.tags.items()):
            if not k.startswith("mlflow."):
                print(f"  tag    {k} = {v}")
        for k, v in sorted(r.data.metrics.items()):
            print(f"  metric {k} = {v}")

    print("\nRECON_DONE")


if __name__ == "__main__":
    main()