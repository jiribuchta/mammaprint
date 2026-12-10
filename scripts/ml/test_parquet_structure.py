#!/usr/bin/env python3
"""Quick test to check parquet file structure."""
import sys
sys.path.insert(0, '/home/novby/Documents/rationAI/mammaprint/mammaprint')

from pathlib import Path
import pandas as pd

def check_parquet_structure(tiles_dir: Path, num_files: int = 5):
    """Check the structure of parquet files."""
    files = list(tiles_dir.glob("*_embed.parquet"))[:num_files]
    
    print(f"Checking {len(files)} files in {tiles_dir}")
    print("=" * 60)
    
    for f in files:
        print(f"\nFile: {f.name}")
        try:
            df = pd.read_parquet(f)
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            if len(df) > 0:
                print(f"  First row keys: {list(df.iloc[0].keys())}")
                # Check if 'score' column exists
                if 'score' in df.columns:
                    print(f"  ✓ Has 'score' column")
                else:
                    print(f"  ✗ Missing 'score' column!")
                    # Check what columns it does have
                    score_like = [c for c in df.columns if 'score' in c.lower()]
                    if score_like:
                        print(f"  Found score-like columns: {score_like}")
            else:
                print(f"  (empty dataframe)")
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    print("\n" + "=" * 60)
    print("Summary:")
    
    # Check first file specifically
    if files:
        df = pd.read_parquet(files[0])
        print(f"First file columns: {list(df.columns)}")
        has_score = 'score' in df.columns
        print(f"Has 'score' column: {has_score}")
        
        if not has_score:
            print("\nThe optimized code expects a 'score' column but it's missing!")
            print("This is why the optimized jobs are failing.")
            print("\nThe original code handles this differently - it doesn't require 'score' to be in the parquet.")

if __name__ == "__main__":
    tiles_dir = Path("/mnt/projects/mammaprint/k_ladder_tiles_train")
    if not tiles_dir.exists():
        print(f"Directory not found: {tiles_dir}")
        print("This test must be run from a context where the PVC is mounted.")
        sys.exit(1)
    
    check_parquet_structure(tiles_dir)
