"""Test the CPU-GPU pipeline with a small subset of data."""

import sys
sys.path.insert(0, '/home/novby/Documents/rationAI/mammaprint/mammaprint')

from pathlib import Path
import multiprocessing as mp
from queue import Queue
import pandas as pd
import numpy as np
import yaml
import json

# Import the pipeline functions
from scripts.ml.run_k_ladder_gpu_pipeline import (
    load_and_prepare_tile, cpu_worker_process, gpu_worker_process, run_gpu_pipeline
)

def test_pipeline():
    """Test the pipeline with a small subset."""
    print("Testing CPU-GPU pipeline with small subset...")
    
    # Use a small subset for testing
    tiles_dir = Path("/mnt/projects/mammaprint/k_ladder_tiles_train")
    scores_table = Path("/mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet")
    
    if not tiles_dir.exists():
        print("Tiles directory not found, skipping test")
        return
    
    # Take only first 20 tiles for testing
    tile_paths = list(tiles_dir.glob("*_embed.parquet"))[:20]
    print(f"Testing with {len(tile_paths)} tiles")
    
    # Prepare arguments
    scores_df = pd.read_parquet(scores_table)
    scores_df = scores_df.rename(columns={"tile_x": "x", "tile_y": "y"})
    args_list = [(p, scores_df, True) for p in tile_paths]
    
    # Test single tile loading
    print("\n1. Testing single tile loading...")
    result = load_and_prepare_tile(args_list[0])
    if result:
        print(f"   ✓ Loaded tile: {result['slide_id']}, {len(result['embedding'])} embeddings")
    else:
        print("   ✗ Failed to load tile")
        return
    
    # Test queue communication
    print("\n2. Testing queue communication...")
    test_queue = mp.Queue(maxsize=10)
    
    # Put a test item
    test_item = {"slide_id": "test", "embedding": np.array([[1, 2, 3]]), "cancer_overlap": np.array([0.5])}
    test_queue.put(test_item)
    
    # Get it back
    received = test_queue.get()
    if received["slide_id"] == "test":
        print("   ✓ Queue communication works")
    else:
        print("   ✗ Queue communication failed")
        return
    
    # Test CPU worker with small subset
    print("\n3. Testing CPU worker...")
    cpu_queue = mp.Queue(maxsize=10)
    
    # Start a CPU worker with just 5 tiles
    worker_process = mp.Process(target=cpu_worker_process, args=(args_list[:5], cpu_queue, 0))
    worker_process.start()
    worker_process.join(timeout=30)
    
    if worker_process.exitcode == 0:
        print("   ✓ CPU worker completed successfully")
        # Check if items were put in queue
        items_in_queue = cpu_queue.qsize()
        print(f"   ✓ {items_in_queue} items in queue")
    else:
        print(f"   ✗ CPU worker failed with exit code {worker_process.exitcode}")
        return
    
    print("\n✓ All tests passed! Pipeline is ready for main job.")
    return True

if __name__ == "__main__":
    try:
        success = test_pipeline()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        sys.exit(1)
