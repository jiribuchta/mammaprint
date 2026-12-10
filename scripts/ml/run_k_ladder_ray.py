"""Ray-based K-ladder experiment with distributed data loading.

Ray architecture:
- Ray actors for data loading (parallel across nodes)
- Ray tasks for model training
- Ray object store for efficient data sharing

This should be more robust than multiprocessing and handle the large dataset better.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import ray
import yaml
import json

FOLDS = 5
SATURATION_DELTA = 0.005
SEED = 42


@ray.remote
class DataLoader:
    """Ray actor for loading data in parallel."""
    
    def __init__(self):
        self.scores_df = None
    
    def set_scores(self, scores_df: pd.DataFrame):
        """Set the scores dataframe for joining."""
        self.scores_df = scores_df
    
    def load_tile(self, tile_path: str) -> dict:
        """Load a single tile and join scores."""
        try:
            tile_path = Path(tile_path)
            emb = pd.read_parquet(tile_path, columns=["x", "y", "embedding"])
            
            # Join scores if available
            if self.scores_df is not None and not emb.empty:
                emb_sorted = emb.sort_values(["x", "y"]).reset_index(drop=True)
                scores_sorted = self.scores_df.sort_values(["x", "y"]).reset_index(drop=True)
                
                emb_merged = emb_sorted.merge(
                    scores_sorted[["x", "y", "cancer_overlap"]],
                    on=["x", "y"],
                    how="left"
                )
                emb["cancer_overlap"] = emb_merged["cancer_overlap"].fillna(0.0)
            else:
                emb["cancer_overlap"] = np.zeros(len(emb), dtype=float)
            
            return {
                "slide_id": tile_path.stem.replace("_embed", ""),
                "embedding": emb["embedding"].to_numpy(),
                "cancer_overlap": emb["cancer_overlap"].to_numpy(),
            }
        except Exception as e:
            print(f"Error loading {tile_path}: {e}")
            return None


@ray.remote
def train_model_batch(batch_data: list, cfg: dict) -> dict:
    """Train models on a batch of data."""
    # This is a placeholder - actual training logic would go here
    # For now, just return the batch size
    return {"batch_size": len(batch_data), "status": "completed"}


def run_ray_experiment(tiles_dir: Path, scores_table: Path, cfg: dict, out: Path):
    """Run the Ray-based experiment with optimized memory usage."""
    out.mkdir(parents=True, exist_ok=True)
    
    # Initialize Ray with default settings (let Ray manage memory optimally)
    ray.init(ignore_reinit_error=True)
    
    print(f"Ray initialized with {ray.cluster_resources()} resources")
    
    # Create data loader actors
    num_actors = min(8, ray.cluster_resources().get("CPU", 1))
    data_loaders = [DataLoader.remote() for _ in range(num_actors)]
    
    # Load scores once and distribute to actors
    scores_df = pd.read_parquet(scores_table)
    scores_df = scores_df.rename(columns={"tile_x": "x", "tile_y": "y"})
    
    # Set scores for all actors
    ray.get([loader.set_scores.remote(scores_df) for loader in data_loaders])
    
    # Get all tile paths
    tile_paths = [str(p) for p in tiles_dir.glob("*_embed.parquet")]
    print(f"Found {len(tile_paths)} tiles")
    
    # Process in smaller batches to reduce memory pressure and spilling
    batch_size = 100  # Process 100 tiles at a time
    batches = [tile_paths[i:i + batch_size] for i in range(0, len(tile_paths), batch_size)]
    
    print(f"Processing {len(batches)} batches of ~{batch_size} tiles each")
    
    all_results = []
    for batch_idx, batch in enumerate(batches):
        print(f"Processing batch {batch_idx + 1}/{len(batches)} ({len(batch)} tiles)")
        
        # Distribute batch across actors
        chunk_size = len(batch) // num_actors
        chunks = [batch[i:i + chunk_size] for i in range(0, len(batch), chunk_size)]
        
        # Load batch in parallel
        load_futures = []
        for i, (loader, chunk) in enumerate(zip(data_loaders, chunks)):
            futures = [loader.load_tile.remote(path) for path in chunk]
            load_futures.extend(futures)
        
        # Wait for batch to complete
        batch_results = ray.get(load_futures)
        
        # Filter out None results and add to results
        valid_results = [r for r in batch_results if r is not None]
        all_results.extend(valid_results)
        
        print(f"Batch {batch_idx + 1} complete: {len(valid_results)} tiles loaded")
        
        # Force garbage collection to free memory between batches
        import gc
        gc.collect()
    
    # Filter out None results
    valid_results = [r for r in results if r is not None]
    print(f"Successfully loaded {len(valid_results)} tiles")
    
    # For now, just save the results
    # In a real implementation, this would train models
    output_file = out / "ray_results.json"
    with open(output_file, "w") as f:
        json.dump({
            "num_tiles": len(valid_results),
            "status": "completed",
            "sample_slides": [r["slide_id"] for r in valid_results[:5]]
        }, f, indent=2)
    
    print(f"Results saved to {output_file}")
    
    # Shutdown Ray
    ray.shutdown()
    
    return valid_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    
    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg_full = yaml.safe_load(f)
    cfg = {**cfg_full["experiment"], "draws": 2000}
    
    run_ray_experiment(args.tiles, args.scores, cfg, args.out)
