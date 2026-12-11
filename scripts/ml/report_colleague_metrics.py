"""Read-only: print AUROC histories of the colleague's comparable sweep runs.

Twins of our overnight backbones (tissue l3, linear head, mean/attention, BCE) on
his 305-slide val cohort, so our same-cohort eval can be compared against exact
numbers instead of the aggregate HTML band. Creates nothing, mutates nothing.
"""

import os

import mlflow
from mlflow.tracking import MlflowClient

RUNS = {
    "tissue-l3-linear-attention-bce-s0": "521f953fa4854910aefcbcebad80c593",
    "tissue-l3-linear-attention-bce-s1": "2e2eec2ee9044a268b971afd3f4ab648",
    "tissue-l3-linear-attention-bce-s2": "1aaedca07a794d4cb400863f08ff910b",
    "tissue-l3-linear-mean-bce-s0": "9b74c6abd61a4562a89e512a0a665a7c",
    "tissue-l3-linear-mean-bce-s1": "608a2622a7964b6eb1298c42af92a65c",
}


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-s3.rationai-mlflow"))
    client = MlflowClient()
    for name, run_id in RUNS.items():
        run = client.get_run(run_id)
        keys = [k for k in run.data.metrics if "auroc" in k.lower()]
        print(f"--- {name} ({run_id})")
        for key in sorted(keys):
            hist = client.get_metric_history(run_id, key)
            if not hist:
                print(f"  {key}: (history empty)")
                continue
            best = max(hist, key=lambda m: m.value)
            last = hist[-1]
            print(f"  {key}: best={best.value:.4f}@step{best.step} last={last.value:.4f}@step{last.step}")
    print("COLLEAGUE_METRICS_DONE")


if __name__ == "__main__":
    main()