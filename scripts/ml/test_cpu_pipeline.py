"""Test the CPU part of the pipeline without GPU."""

import sys
sys.path.insert(0, '/home/novby/Documents/rationAI/mammaprint/mammaprint')

from pathlib import Path
import multiprocessing as mp
from queue import Queue
import pandas as pd
import numpy as np

# Import the pipeline functions
from scripts.ml.run_k_ladder_gpu_pipeline import load_and_prepare_tile, cpu_worker_process

def test_cpu_pipeline():
    """Test the CPU pipeline components."""
    print("Testing CPU pipeline components...")
    
    # Use a small subset for testing
    tiles_dir = Path("/mnt/projects/mammaprint/k_ladder_tiles_train")
    scores_table = Path("/mnt/projects/mammaprint/mou_2_224_cancer_mask/tiles.parquet")
    
    if not tiles_dir.exists():
        print("Tiles directory not found, skipping test")
        return False
    
    # Take a small subset for testing
    tile_paths = list(tiles_dir.glob("*_embed.parquet"))[:10]
    print(f"Testing with {len(tile_paths)} tiles")
    
    # Test single tile loading
    print("\n1. Testing single tile loading...")
    scores_df = pd.read_parquet(scores_table)
    scores_df = scores_df.rename(columns={"tile_x": "x", "tile_y": "y"})
    args_list = [(p, scores_df, True) for p in tile_paths]
    
    result = load_and_prepare_tile(args_list[0])
    if result:
        print(f"   ✓ Loaded tile: {result['slide_id']}, {len(result['embedding'])} embeddings")
        print(f"   ✓ Embedding shape: {result['embedding'].shape}")
        print(f"   ✓ Cancer overlap shape: {result['cancer_overlap'].shape}")
    else:
        print("   ✗ Failed to load tile")
        return False
    
    # Test CPU worker with small subset
    print("\n2. Testing CPU worker process...")
    cpu_queue = mp.Queue(maxsize=20)
    
    # Start CPU worker with first 5 tiles
    worker_process = mp.Process(target=cpu_worker_process, args=(args_list[:5], cpu_queue, 0))
    worker_process.start()
    worker_process.join(timeout=60)
    
    if worker_process.exitcode == 0:
        print("   ✓ CPU worker completed successfully")
        items_in_queue = cpu_queue.qsize()
        print(f"   ✓ {items_in_queue} items in queue")
        
        # Check a few items
        for i in range(min(3, items_in_queue)):
            item = cpu_queue.get()
            print(f"   ✓ Item {i}: {item['slide_id']}, embedding shape {item['embedding'].shape}")
    else:
        print(f"   ✗ CPU worker failed with exit code {worker_process.exitcode}")
        return False
    
    print("\n✓ CPU pipeline tests passed!")
    print("The CPU part is working correctly.")
    print("GPU part will be tested when GPU resources are available.")
    return True

if __name__ == "__main__":
    try:
        success = test_cpu_pipeline()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
