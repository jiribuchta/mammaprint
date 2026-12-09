"""K-ladder experiment with Ray + GPU acceleration."""

import ray
from ray import tune
import cupy as cp
from cuml.linear_model import Ridge, LogisticRegression
import pandas as pd
import numpy as np
from pathlib import Path
import typer
import yaml
import mlflow
from typing import Optional
import time

SEED = 42
ALPHA = 100.0
FOLDS = 5
BOOTSTRAP_DRAWS = 1000

SCORES_URI = "mlflow-artifacts:/3/698ec2dcda3a4b7aa57b250dbbbfaec0/artifacts/mou_2_224_cancer_mask"


@ray.remote(num_gpus=0.1)  # MIG 10GB profile
def fit_one_model(Xtr, ytr, Xte, head, alpha):
    """Fit one model on GPU using cuML."""
    if head == "ridge":
        model = Ridge(alpha=alpha)
        model.fit(cp.asarray(Xtr), cp.asarray(ytr))
        return cp.asnumpy(model.predict(cp.asarray(Xte)))
    else:
        model = LogisticRegression(C=1.0, max_iter=2000)
        model.fit(cp.asarray(Xtr), cp.asarray(ytr))
        return cp.asnumpy(model.decision_function(cp.asarray(Xte)))


def download_scores(out_dir: Path):
    """Download scores table from MLflow."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading scores from MLflow...")
    local = mlflow.artifacts.download_artifacts(SCORES_URI)
    
    if Path(local).is_dir():
        import shutil
        shutil.copy2(Path(local) / "tiles.parquet", out_dir / "tiles.parquet")
        shutil.copy2(Path(local) / "slides.parquet", out_dir / "slides.parquet")
    else:
        import shutil
        shutil.copy2(local, out_dir / "tiles.parquet")
    
    print(f"Scores downloaded to {out_dir}")


def load_tiles_with_scores(tiles_dir: Path, scores_path: Path):
    """Load embeddings and join scores on-the-fly."""
    import pyarrow.parquet as pq
    
    # Load scores
    scores_df = pd.read_parquet(scores_path / "tiles.parquet")
    slides_df = pd.read_parquet(scores_path / "slides.parquet")
    
    # Build hash -> slide_id mapping
    hash_to_slide = {row.id: Path(row.path).stem for _, row in slides_df.iterrows()}
    
    tiles = {}
    for p in sorted(tiles_dir.glob("*_embed.parquet")):
        slide_id = p.stem.replace("_embed", "")
        
        # Find hash for this slide
        slide_hash = None
        for h, sid in hash_to_slide.items():
            if sid == slide_id:
                slide_hash = h
                break
        
        if not slide_hash:
            continue
        
        # Load embeddings
        table = pq.read_table(p, columns=["x", "y", "embedding"])
        emb = np.stack([np.asarray(v, dtype=np.float32) for v in table.column("embedding")])
        
        # Load scores for this slide
        slide_scores = scores_df[scores_df.slide_id == slide_hash]
        if len(slide_scores) == 0:
            scores = np.zeros(len(emb))
        else:
            # Join on (x, y)
            embed_df = pd.DataFrame({"x": table.column("x").to_pylist(), "y": table.column("y").to_pylist()})
            merged = embed_df.merge(slide_scores[["x", "y", "cancer_overlap"]], on=["x", "y"], how="left")
            scores = merged["cancer_overlap"].fillna(0.0).to_numpy().astype(float)
        
        tiles[slide_id] = {"embedding": emb, "score": scores}
    
    return tiles


def arm_indices(n, scores, k, kind, rep):
    if kind == "top":
        return np.argsort(-scores, kind="stable")[:k]
    rng = np.random.default_rng(SEED + 1000 * rep)
    return rng.choice(n, size=k, replace=False)


def build_arms(tiles, cfg):
    """Build all arms (parent, topK, randomK)."""
    slide_ids = sorted(tiles)
    arms = {"parent": ([], [], [])}
    
    for s in slide_ids:
        t = tiles[s]
        n = t["embedding"].shape[0]
        arms["parent"][0].append(s)
        arms["parent"][1].append(t["embedding"].mean(0))
        arms["parent"][2].append(n)
        
        for k in cfg["k_values"]:
            if n < k:
                continue
            for kind in ("top", "random"):
                for rep in range(cfg.get("random_reps", 3) if kind == "random" else 1):
                    label = f"{kind}{k}" if kind == "top" else f"random{k}_r{rep}"
                    if label not in arms:
                        arms[label] = ([], [], [])
                    idx = arm_indices(n, t["score"], k, kind, rep)
                    arms[label][0].append(s)
                    arms[label][1].append(t["embedding"][idx].mean(0))
                    arms[label][2].append(int(len(idx)))
    
    return {
        label: (np.array(ids), np.array(np.stack(xs)), np.array(cs))
        for label, (ids, xs, cs) in arms.items()
    }


def main(
    config: Path = typer.Option(..., help="Config YAML"),
    roster: Path = typer.Option(..., help="Roster CSV"),
    tiles: Path = typer.Option(..., help="Tiles directory"),
    out: Path = typer.Option(..., help="Output directory"),
    scores_cache: Path = typer.Option(Path("/tmp/k_ladder_scores"), help="Scores cache dir"),
):
    """Run K-ladder experiment with Ray + GPU."""
    ray.init()
    
    cfg = yaml.safe_load(config.read_text())["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    
    # Download scores if needed
    if not (scores_cache / "tiles.parquet").exists():
        download_scores(scores_cache)
    
    # Load data
    print("Loading tiles...")
    tiles_data = load_tiles_with_scores(tiles, scores_cache)
    print(f"Loaded {len(tiles_data)} slides")
    
    # Build arms
    print("Building arms...")
    arms = build_arms(tiles_data, cfg)
    print(f"Built {len(arms)} arms")
    
    # Load roster
    roster_df = pd.read_csv(roster)
    if "family" not in roster_df.columns:
        import re
        def canon(record):
            fam = re.sub(r"-\d+$", "", str(record))
            year, delim, number = fam.partition("/")
            return f"{int(year)}/{int(number)}" if delim and year.isdigit() and number.isdigit() else fam
        roster_df["family"] = roster_df["record_num"].map(canon)
    
    # Run experiment with Ray
    results = []
    for label, (ids, X, counts) in arms.items():
        print(f"Fitting {label} ({len(ids)} slides)...")
        
        train = roster_df[roster_df.split == "train"]
        val = roster_df[roster_df.split == "val"]
        
        tr_ids = [s for s in ids if s in set(train.slide_id)]
        va_ids = [s for s in ids if s in set(val.slide_id)]
        
        if not tr_ids or not va_ids:
            continue
        
        pos = {s: i for i, s in enumerate(ids)}
        Xt = X[[pos[s] for s in tr_ids]]
        Xv = X[[pos[s] for s in va_ids]]
        
        vpos = {s: i for i, s in enumerate(val.slide_id)}
        va_labels = (val.mammaprint_index.to_numpy() >= 0).astype(int)[[vpos[s] for s in va_ids]]
        
        # Fit on GPU
        start = time.time()
        val_pred = ray.get(fit_one_model.remote(Xt, (train.mammaprint_index.to_numpy() >= 0).astype(int), Xv, "ridge", ALPHA))
        elapsed = time.time() - start
        
        print(f"  Fitted in {elapsed:.1f}s")
        
        # Compute AUROC
        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(va_labels, val_pred)
        
        results.append({
            "arm": label,
            "n_train": len(tr_ids),
            "n_val": len(va_ids),
            "val_auc": val_auc,
        })
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(out / "results.csv", index=False)
    print(f"\nResults saved to {out / 'results.csv'}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    typer.run(main)
