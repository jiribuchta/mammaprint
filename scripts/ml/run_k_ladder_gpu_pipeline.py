"""K-ladder experiment with CPU-GPU pipeline architecture.

Architecture:
- CPU workers: Load and prepare data in parallel
- GPU worker: Receives prepared data and runs model training
- Queue: Buffers data between CPU and GPU

This allows:
- CPU workers to saturate all 8 cores with data preparation
- GPU to stay busy training models
- Memory efficiency: only queue buffer in memory at once
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import multiprocessing as mp
from queue import Queue
import torch
import yaml
import json
from functools import partial

FOLDS = 5
SATURATION_DELTA = 0.005
SEED = 42


def load_and_prepare_tile(args):
    """CPU worker: Load a single tile and prepare it for GPU."""
    tile_path, scores_df, join_on_score = args
    
    try:
        # Read only the columns we need
        emb = pd.read_parquet(tile_path, columns=["x", "y", "embedding"], memory_map=True)
        
        # Join scores if needed
        if scores_df is not None and not emb.empty and join_on_score:
            emb_sorted = emb.sort_values(["x", "y"]).reset_index(drop=True)
            scores_sorted = scores_df.sort_values(["x", "y"]).reset_index(drop=True)
            
            emb_merged = emb_sorted.merge(
                scores_sorted[["x", "y", "cancer_overlap"]],
                on=["x", "y"],
                how="left"
            )
            emb["cancer_overlap"] = emb_merged["cancer_overlap"].fillna(0.0)
        else:
            emb["cancer_overlap"] = np.zeros(len(emb), dtype=float)
        
        # Convert to numpy and return
        return {
            "slide_id": tile_path.stem.replace("_embed", ""),
            "embedding": emb["embedding"].to_numpy(),
            "cancer_overlap": emb["cancer_overlap"].to_numpy(),
        }
    except Exception as e:
        print(f"Error loading {tile_path}: {e}")
        return None


def cpu_worker_process(args_list, queue: Queue, worker_id: int):
    """CPU worker process: Load tiles and put them in queue."""
    for i, args in enumerate(args_list):
        result = load_and_prepare_tile(args)
        if result:
            queue.put(result)
        
        if i % 50 == 0:
            print(f"Worker {worker_id}: Processed {i}/{len(args_list)} tiles")


def gpu_worker_process(queue: Queue, results_queue: Queue, cfg: dict):
    """GPU worker: Receive prepared data and train models."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GPU worker using device: {device}")
    
    # Accumulate data for training
    all_data = {}
    batch_size = 100
    
    while True:
        try:
            # Get data from queue (with timeout to check if we should stop)
            item = queue.get(timeout=30)
            if item is None:  # Sentinel to stop
                break
            
            slide_id = item["slide_id"]
            all_data[slide_id] = item
            
            # Process batch when we have enough
            if len(all_data) >= batch_size:
                # TODO: Train models on batch
                # For now, just accumulate
                pass
                
        except Exception as e:
            print(f"GPU worker error: {e}")
            break
    
    # Put results in output queue
    results_queue.put(all_data)


def run_gpu_pipeline(tiles_dir: Path, scores_table: Path, cfg: dict, out: Path):
    """Run the CPU-GPU pipeline."""
    out.mkdir(parents=True, exist_ok=True)
    
    # Prepare arguments
    tile_paths = sorted(tiles_dir.glob("*_embed.parquet"))
    scores_df = pd.read_parquet(scores_table)
    scores_df = scores_df.rename(columns={"tile_x": "x", "tile_y": "y"})
    
    args_list = [(p, scores_df, True) for p in tile_paths]
    
    # Create queues
    data_queue = mp.Queue(maxsize=50)  # Buffer up to 50 tiles
    results_queue = mp.Queue()
    
    # Split work among CPU workers
    num_cpu_workers = 8
    chunk_size = len(args_list) // num_cpu_workers
    cpu_chunks = [args_list[i:i + chunk_size] for i in range(0, len(args_list), chunk_size)]
    
    # Start CPU workers
    cpu_processes = []
    for i, chunk in enumerate(cpu_chunks):
        p = mp.Process(target=cpu_worker_process, args=(chunk, data_queue, i))
        p.start()
        cpu_processes.append(p)
    
    # Start GPU worker
    gpu_process = mp.Process(target=gpu_worker_process, args=(data_queue, results_queue, cfg))
    gpu_process.start()
    
    # Wait for CPU workers to finish
    for p in cpu_processes:
        p.join()
    
    # Signal GPU worker to stop
    data_queue.put(None)
    gpu_process.join()
    
    # Get results
    all_data = results_queue.get()
    print(f"Pipeline completed: {len(all_data)} tiles processed")
    
    return all_data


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
    
    run_gpu_pipeline(args.tiles, args.scores, cfg, args.out)
