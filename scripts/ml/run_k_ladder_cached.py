"""Optimized K-ladder: pre-compute and cache arm structures to avoid rebuilding them."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import multiprocessing as mp

# Import the original functions
from scripts.ml.run_k_ladder import (
    build_means, evaluate, load_tiles, family_folds, FOLDS, ALPHA, RANDOM_REPS,
    SATURATION_DELTA
)

def preload_and_cache(tiles_dir: Path, scores_table: Path, cache_dir: Path, cfg: dict):
    """Pre-compute arm structures and cache them to disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Load tiles once
    print("Loading tiles...")
    tiles = load_tiles(tiles_dir, scores_table)
    print(f"Loaded {len(tiles)} slides")
    
    # Build arms once
    print("Building arm structures...")
    arms = build_means(tiles, cfg)
    print(f"Built {len(arms)} arms")
    
    # Cache each arm to disk
    print("Caching arms to disk...")
    for label, (ids, X, counts) in arms.items():
        cache_path = cache_dir / f"{label}.npz"
        np.savez_compressed(
            cache_path,
            ids=ids,
            X=X,
            counts=counts
        )
        print(f"  Cached {label}: {len(ids)} slides, {X.shape}")
    
    print(f"Cached {len(arms)} arms to {cache_dir}")

def load_cached_arms(cache_dir: Path) -> dict:
    """Load cached arm structures from disk."""
    arms = {}
    for cache_file in cache_dir.glob("*.npz"):
        label = cache_file.stem
        data = np.load(cache_file)
        arms[label] = (data['ids'], data['X'], data['counts'])
    return arms

def run_cached(roster_path: Path, cache_dir: Path, cfg: dict, out: Path) -> int:
    """Run experiment using cached arms."""
    out.mkdir(parents=True, exist_ok=True)
    roster = pd.read_csv(roster_path)
    
    # Add family column
    if "family" not in roster.columns:
        def canonical_family(record_num: str) -> str:
            s = str(record_num).strip()
            s = s.split("-")[0]
            s = s.replace("/", "_").replace("-", "_").upper()
            if "_" in s:
                parts = s.split("_")
                if len(parts) >= 2 and parts[0].isdigit() and len(parts[0]) == 4:
                    s = f"{parts[0]}/{parts[1].zfill(5)}"
            return s
        roster["family"] = roster["record_num"].map(canonical_family)
    
    # Load cached arms
    print("Loading cached arms...")
    arms = load_cached_arms(cache_dir)
    print(f"Loaded {len(arms)} cached arms")
    
    # Run evaluation
    print("Running evaluation...")
    checkpoint_dir = out / "checkpoint"
    df = evaluate(arms, roster, cfg, checkpoint_dir)
    
    # Save results
    df.to_csv(out / "results.csv", index=False)
    
    verdicts = {}
    for head in df["head"].unique():
        verdicts[head] = {"arm_rows": int((df["head"] == head).sum())}
    summary = {"arms": df.to_dict("records"), "verdicts": verdicts}
    (out / "summary.json").write_text(
        __import__("json").dumps(summary, indent=2, default=str)
    )
    print(df.to_string(index=False))
    return 0

if __name__ == "__main__":
    import argparse
    import yaml
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preload", "run"], required=True)
    parser.add_argument("--tiles", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--out", type=Path)
    
    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    if args.mode == "preload":
        preload_and_cache(args.tiles, args.scores, args.cache, cfg)
    else:
        run_cached(args.roster, args.cache, cfg, args.out)
