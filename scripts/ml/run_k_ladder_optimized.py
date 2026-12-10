"""Optimized K-ladder experiment with parallel loading and pre-joined scores.

Key optimizations:
1. Parallel loading of parquet files using multiprocessing
2. Pre-join cancer_overlap scores during tile creation (if scores not already joined)
3. Lazy loading of arm structures to reduce peak memory
4. Checkpointing to resume from last completed arm
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import yaml
import json
from functools import partial

FOLDS = 5
SATURATION_DELTA = 0.005
SEED = 42


def load_single_tile(args):
    """Load a single tile parquet file and join scores. Optimized for I/O."""
    tile_path, scores_df, join_on_score = args
    
    try:
        # Read only the columns we need (x, y, embedding) - score is not in _embed.parquet
        emb = pd.read_parquet(tile_path, columns=["x", "y", "embedding"], memory_map=True)
        
        # Join scores if needed - do this efficiently
        if scores_df is not None and not emb.empty:
            if join_on_score:
                # Join from scores table using regular merge (more reliable than merge_asof for multiple keys)
                # Sort both by coordinates for efficient merge
                emb_sorted = emb.sort_values(["x", "y"]).reset_index(drop=True)
                scores_sorted = scores_df.sort_values(["x", "y"]).reset_index(drop=True)
                
                # Use regular merge for spatial join
                emb_merged = emb_sorted.merge(
                    scores_sorted[["x", "y", "cancer_overlap"]],
                    on=["x", "y"],
                    how="left"
                )
                emb["cancer_overlap"] = emb_merged["cancer_overlap"].fillna(0.0)
            else:
                # Fallback: use zeros if no scores
                emb["cancer_overlap"] = np.zeros(len(emb), dtype=float)
        else:
            # If no scores, use zeros
            emb["cancer_overlap"] = np.zeros(len(emb), dtype=float)
        
        return tile_path.stem, emb[["embedding", "cancer_overlap"]].to_dict("list")
    except Exception as e:
        print(f"Error loading {tile_path}: {e}")
        return None


def load_chunk(args_list):
    """Load a chunk of tiles sequentially within one process."""
    results = []
    for args in args_list:
        result = load_single_tile(args)
        if result:
            results.append(result)
    return results


def load_tiles_parallel(tiles_dir: Path, scores_table: Optional[Path] = None, max_workers: int = 8) -> dict:
    """Load tile archives in parallel with optimized I/O."""
    tile_paths = sorted(tiles_dir.glob("*_embed.parquet"))
    
    # Load scores table once
    scores_df = None
    join_on_score = False
    if scores_table:
        scores_df = pd.read_parquet(scores_table)
        scores_df = scores_df.rename(columns={"tile_x": "x", "tile_y": "y"})
        join_on_score = True
    
    tiles = {}
    
    # Prepare arguments
    args_list = [(p, scores_df, join_on_score) for p in tile_paths]
    
    # Load in parallel with multiple processes
    # Use ProcessPoolExecutor with chunking to reduce overhead
    print(f"Loading {len(tile_paths)} tiles in parallel with {max_workers} workers...")
    
    # Split into chunks to reduce inter-process communication overhead
    chunk_size = len(tile_paths) // (max_workers * 2)  # 2 chunks per worker
    chunks = [args_list[i:i + chunk_size] for i in range(0, len(args_list), chunk_size)]
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all chunks using module-level function
        futures = [executor.submit(load_chunk, chunk) for chunk in chunks]
        
        for i, future in enumerate(as_completed(futures), 1):
            chunk_results = future.result()
            for slide_id, tile_data in chunk_results:
                tiles[slide_id] = {
                    "embedding": np.array(tile_data["embedding"]),
                    "cancer_overlap": np.array(tile_data["cancer_overlap"]),
                    # Use cancer_overlap as score for compatibility
                    "score": np.array(tile_data["cancer_overlap"]),
                }
            
            if i % 4 == 0:  # Report progress every 4 chunks
                print(f"  Processed {i}/{len(chunks)} chunks ({len(tiles)} tiles loaded)")
    
    print(f"Loaded {len(tiles)} tiles")
    return tiles


def build_means_lazy(tiles: dict, cfg: dict):
    """Build arm structures lazily to reduce peak memory."""
    arms = {}
    ks = sorted(int(k) for k in cfg["k_values"])
    rng = np.random.default_rng(SEED)
    
    # Parent arm: mean of all tiles
    parent_slides = []
    parent_embs = []
    for sid, t in tiles.items():
        parent_slides.append(sid)
        parent_embs.append(t["embedding"].mean(0))
    arms["parent"] = (np.array(parent_slides), np.array(parent_embs), None)
    
    # K arms
    for k in ks:
        eligible = {s: t for s, t in tiles.items() if t["embedding"].shape[0] >= k}
        if not eligible:
            continue
        
        # Top-K arm
        top_ids = []
        top_embs = []
        for sid, t in eligible.items():
            idx = np.argsort(t["cancer_overlap"])[::-1][:k]
            top_ids.append(sid)
            top_embs.append(t["embedding"][idx].mean(0))
        arms[f"top{k}"] = (np.array(top_ids), np.array(top_embs), None)
        
        # Random-K arms
        for r in range(1, int(cfg.get("random_reps", 3)) + 1):
            rnd_ids = []
            rnd_embs = []
            for sid, t in eligible.items():
                idx = rng.choice(t["embedding"].shape[0], k, replace=False)
                rnd_ids.append(sid)
                rnd_embs.append(t["embedding"][idx].mean(0))
            arms[f"random{k}_r{r}"] = (np.array(rnd_ids), np.array(rnd_embs), None)
    
    return arms


def save_arms_cache(arms: dict, cache_dir: Path):
    """Save arm structures to disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for label, (ids, X, counts) in arms.items():
        cache_path = cache_dir / f"{label}.npz"
        np.savez_compressed(cache_path, ids=ids, X=X, counts=counts)
    print(f"Cached {len(arms)} arms to {cache_dir}")


def load_arms_cache(cache_dir: Path) -> dict:
    """Load cached arm structures."""
    arms = {}
    for cache_file in cache_dir.glob("*.npz"):
        label = cache_file.stem
        data = np.load(cache_file)
        arms[label] = (data['ids'], data['X'], data['counts'])
    print(f"Loaded {len(arms)} cached arms from {cache_dir}")
    return arms


def canonical_family(record_num: str) -> str:
    """E86 family canonicalization."""
    s = str(record_num).strip()
    s = s.split("-")[0]
    s = s.replace("/", "_").replace("-", "_").upper()
    if "_" in s:
        parts = s.split("_")
        if len(parts) >= 2 and parts[0].isdigit() and len(parts[0]) == 4:
            s = f"{parts[0]}/{parts[1].zfill(5)}"
    return s


def family_folds(families: np.ndarray, n_folds: int = FOLDS) -> np.ndarray:
    """Assign fold ids at family level (deterministic)."""
    uniq = sorted(set(families))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(uniq))
    fold_of_family = {uniq[i]: perm[i] % n_folds for i in range(len(uniq))}
    return np.array([fold_of_family[f] for f in families])


def ridge_fit_predict(Xtr, ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr_s = (Xtr - mu) / sd
    Xte_s = (Xte - mu) / sd
    A = Xtr_s.T @ Xtr_s + alpha * np.eye(Xtr_s.shape[1])
    b = Xtr_s.T @ ytr
    w = np.linalg.solve(A, b)
    return Xte_s @ w


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = labels.sum(), (1 - labels).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _fit_arm(args):
    """Fit one arm on 5 family-CV folds and predict val. Returns row + val predictions."""
    (label, (ids, X, counts), head, alpha, train_ids, val_ids, tpos, vpos,
     labels, idx, folds, fam_train, n_folds) = args
    
    keep = [i for i, s in enumerate(train_ids) if s in set(ids)]
    Xtr_all = X[keep]
    ytr_all = labels[idx][[tpos[train_ids[i]] for i in keep]]
    fams = fam_train[keep]
    oof = np.full(len(ytr_all), np.nan)
    for f in range(n_folds):
        tr = folds[keep] != f
        te = ~tr
        oof[te] = ridge_fit_predict(Xtr_all[tr], ytr_all[tr], Xtr_all[te], alpha)
    train_score = float(auc(oof[~np.isnan(oof)], ytr_all[~np.isnan(oof)]))
    
    val_keep = [s for s in ids if s in vpos]
    vidx = [np.where(ids == s)[0][0] for s in val_keep]
    val_pred = X[vidx] @ np.linalg.solve(
        Xtr_all.T @ Xtr_all + alpha * np.eye(Xtr_all.shape[1]), Xtr_all.T @ ytr_all
    ) if len(vidx) else np.array([])
    
    row = {
        "head": head, "arm": label, "n_train": len(keep), "n_val": len(val_keep),
        "train_oof_auc": train_score, "val_auc": float(auc(val_pred, labels[idx][[vpos[s] for s in val_keep]])) if len(val_keep) else np.nan,
    }
    return row, (val_keep, val_pred)


def paired_delta_ci(deltas, labels_sub, n_boot=2000):
    rng = np.random.default_rng(SEED)
    obs = float(np.mean(deltas))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(deltas), len(deltas))
        if labels_sub[i].sum() in (0, len(i)):
            boot[b] = np.nan
        else:
            boot[b] = np.mean(deltas[i])
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return obs, float(lo), float(hi)


def evaluate(arms: dict, roster: pd.DataFrame, cfg: dict, checkpoint_dir: Optional[Path] = None) -> pd.DataFrame:
    """Run experiment with checkpointing."""
    train = roster[roster.split == "train"].reset_index(drop=True)
    val = roster[roster.split == "val"].reset_index(drop=True)
    idx = roster["mammaprint_index"].to_numpy(dtype=float)
    labels = (idx >= 0).astype(int)
    vpos = {s: i for i, s in enumerate(val.slide_id)}
    train_ids = train.slide_id.to_numpy()
    tpos = {s: i for i, s in enumerate(train_ids)}
    fam_train = train["family"].to_numpy()
    folds = family_folds(fam_train)

    rows = []
    val_preds: dict[str, tuple[list, np.ndarray]] = {}
    
    # Load checkpoint if exists
    completed_arms = set()
    if checkpoint_dir and (checkpoint_dir / "checkpoint.json").exists():
        checkpoint = json.loads((checkpoint_dir / "checkpoint.json").read_text())
        completed_arms = set(checkpoint.get("completed_arms", []))
        if (checkpoint_dir / "partial_results.csv").exists():
            partial_df = pd.read_csv(checkpoint_dir / "partial_results.csv")
            rows = partial_df.to_dict("records")
        print(f"[CHECKPOINT] Resuming from {len(completed_arms)} completed arms")
    
    for head in cfg.get("heads", ["ridge"]):
        # Prepare all arm arguments
        arm_args = []
        for label, (ids, X, counts) in arms.items():
            if label in completed_arms:
                continue  # Skip already completed arms
            arm_args.append((
                label, (ids, X, counts), head, cfg["alpha"],
                train_ids, val.slide_id.to_numpy(), tpos, vpos, labels, idx, folds, fam_train, FOLDS
            ))
        
        if not arm_args:
            continue
        
        # Process arms in batches
        batch_size = 4
        for i in range(0, len(arm_args), batch_size):
            batch = arm_args[i:i + batch_size]
            print(f"[BATCH] Processing arms {i+1}-{min(i+batch_size, len(arm_args))}/{len(arm_args)}")
            
            # Parallelize across arms
            with mp.Pool(processes=min(len(batch), mp.cpu_count())) as pool:
                results = pool.map(_fit_arm, batch)
            
            for row_data, (va_ids, val_pred) in results:
                rows.append(row_data)
                val_preds[row_data["arm"]] = (va_ids, val_pred)
                
                # Save checkpoint after each arm
                if checkpoint_dir:
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    completed_arms.add(row_data["arm"])
                    (checkpoint_dir / "checkpoint.json").write_text(json.dumps({
                        "completed_arms": list(completed_arms),
                        "total_arms": len(arms) * len(cfg.get("heads", ["ridge"]))
                    }))
                    pd.DataFrame(rows).to_csv(checkpoint_dir / "partial_results.csv", index=False)
                    print(f"[CHECKPOINT] Saved arm {row_data['arm']} ({len(completed_arms)} completed)")
    
    df = pd.DataFrame(rows)
    # Add confidence intervals
    df_ci = []
    for head in df["head"].unique():
        d = df[df["head"] == head]
        parent_ids, parent_pred = val_preds["parent"]
        p_pos = {s: i for i, s in enumerate(parent_ids)}
        rows_ci = []
        for label in d["arm"]:
            if label == "parent":
                rows_ci.append({"arm": label, "delta_auroc": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
                continue
            va_ids, pred = val_preds[label]
            sub = np.array([p_pos[s] for s in va_ids])
            sub_labels = labels[[vpos[s] for s in va_ids]]
            mean, lo, hi = paired_delta_ci(pred, parent_pred[sub], sub_labels)
            rows_ci.append({"arm": label, "delta_auroc": mean, "ci_lo": lo, "ci_hi": hi})
        df_ci.append(pd.DataFrame(rows_ci).merge(d, on="arm"))
    df = pd.concat(df_ci, ignore_index=True)
    
    return df


def run_optimized(roster_path: Path, tiles_dir: Path, scores_table: Optional[Path], cfg: dict, out: Path, use_cache: bool = False):
    """Run optimized experiment."""
    out.mkdir(parents=True, exist_ok=True)
    roster = pd.read_csv(roster_path)
    
    # Add family column if needed
    if "family" not in roster.columns:
        roster["family"] = roster["record_num"].map(canonical_family)
    
    cache_dir = out / "arms_cache"
    
    if use_cache and cache_dir.exists():
        # Load from cache
        arms = load_arms_cache(cache_dir)
    else:
        # Load tiles in parallel
        tiles = load_tiles_parallel(tiles_dir, scores_table, max_workers=8)
        
        # Build arms lazily
        arms = build_means_lazy(tiles, cfg)
        
        # Cache for future runs
        save_arms_cache(arms, cache_dir)
    
    # Run experiment with checkpointing
    checkpoint_dir = out / "checkpoint"
    df = evaluate(arms, roster, cfg, checkpoint_dir)
    
    # Save results
    df.to_csv(out / "results.csv", index=False)
    
    # Save summary
    verdicts = {}
    for head in df["head"].unique():
        verdicts[head] = {"arm_rows": int((df["head"] == head).sum())}
    summary = {"arms": df.to_dict("records"), "verdicts": verdicts}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--use-cache", action="store_true")
    
    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg_full = yaml.safe_load(f)
    
    # Extract experiment section like the original script does
    cfg = {**cfg_full["experiment"], "draws": 2000}
    
    run_optimized(args.roster, args.tiles, args.scores, cfg, args.out, args.use_cache)
