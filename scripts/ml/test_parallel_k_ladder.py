"""Quick test of optimized K-ladder with parallelization."""

from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import sys

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.ml.run_k_ladder import run

def test_parallel_k_ladder():
    """Test with 10 slides, 3 K values."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tiles_dir = td / "tiles"
        out = td / "out"
        tiles_dir.mkdir()
        
        # Create synthetic data: 10 slides, ~200 tiles each
        rng = np.random.default_rng(42)
        n_slides = 10
        n_tiles = 200
        dim = 64
        
        rows = []
        for i in range(n_slides):
            n = n_tiles + rng.integers(-50, 50)  # vary tile count
            emb = rng.normal(0, 1, (n, dim))
            score = rng.normal(0, 1, n)
            
            pd.DataFrame({
                "x": np.arange(n),
                "y": np.zeros(n),
                "embedding": list(emb),
                "score": score,
            }).to_parquet(tiles_dir / f"S{i:03d}.parquet")
            
            rows.append({
                "slide_id": f"S{i:03d}",
                "split": "train" if i < 7 else "val",
                "record_num": f"R{i // 3}",
                "mammaprint_index": rng.normal(0, 1),
            })
        
        roster_path = td / "roster.csv"
        pd.DataFrame(rows).to_csv(roster_path, index=False)
        
        # Config: 3 K values
        cfg = {
            "k_values": [50, 100, 150],
            "alpha": 100.0,
            "heads": ["ridge"],
            "folds": 5,
            "random_reps": 2,
        }
        
        print("Testing optimized K-ladder with parallelization...")
        print(f"  Slides: {n_slides}")
        print(f"  K values: {cfg['k_values']}")
        print(f"  Heads: {cfg['heads']}")
        
        rc = run(roster_path, tiles_dir, cfg, out)
        
        print(f"\n✅ Test completed with rc={rc}")
        print(f"Results: {out / 'results.csv'}")
        print(f"Summary: {out / 'summary.json'}")
        
        # Check results exist
        assert (out / "results.csv").exists()
        assert (out / "summary.json").exists()
        
        results = pd.read_csv(out / "results.csv")
        print(f"\nResults shape: {results.shape}")
        print(results[["arm", "val_auc"]].head(10))
        
        return rc == 0

if __name__ == "__main__":
    success = test_parallel_k_ladder()
    sys.exit(0 if success else 1)
