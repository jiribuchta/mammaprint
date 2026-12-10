"""Streaming K-ladder experiment: one slide at a time, nothing accumulates except means.

Same arms/heads/verdicts as run_k_ladder.py, but tile archives are streamed from disk:
peak memory is the scores table + slide-level arm means (~1-2 GB), not all embeddings (~118 GB).
No Ray, no object store, no spilling.

Usage:  python -m scripts.ml.run_k_ladder_streaming --config configs/experiment/k_ladder.yaml
        python -m scripts.ml.run_k_ladder_streaming --self-test
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from scripts.ml.run_k_ladder import (
    ALPHA,
    BOOTSTRAP_DRAWS,
    FOLDS,
    RANDOM_REPS,
    SATURATION_DELTA,
    arm_indices,
    build_means,
    evaluate,
    verdicts,
)

# Set in the parent before the pool forks; workers inherit it copy-on-write.
_SCORES: dict = {}


def load_scores(scores_table: Path) -> dict:
    """slide_id -> per-slide (x, y, cancer_overlap) frame for the on-the-fly join."""
    df = pd.read_parquet(scores_table, columns=["slide_id", "x", "y", "cancer_overlap"])
    slides_df = pd.read_parquet(scores_table.parent / "slides.parquet")
    hash_to_slide = {row.id: Path(row.path).stem for _, row in slides_df.iterrows()}
    df["slide_id"] = df["slide_id"].map(hash_to_slide)
    df = df[df["slide_id"].notna()]
    return {sid: g for sid, g in df.groupby("slide_id")}


def _arm_means(emb: np.ndarray, score: np.ndarray, k_values) -> dict:
    """Per-arm (mean_vector, n_tiles) for one slide. K arms skip slides with < K tiles,
    matching build_means() in run_k_ladder.py."""
    n = emb.shape[0]
    out = {"parent": (emb.mean(0), n)}
    for k in k_values:
        if n < k:
            continue
        top_idx = arm_indices(n, score, k, "top", 0)
        out[f"top{k}"] = (emb[top_idx].mean(0), k)
        for rep in range(RANDOM_REPS):
            idx = arm_indices(n, score, k, "random", rep)
            out[f"random{k}_r{rep}"] = (emb[idx].mean(0), k)
    return out


def process_slide(path: str, k_values) -> tuple:
    """Load ONE slide's tiles from disk, join scores, return arm means. ~80 MB peak."""
    p = Path(path)
    slide_id = p.stem
    if slide_id.endswith("_embed"):
        slide_id = slide_id[: -len("_embed")]
    table = pq.read_table(p, columns=["x", "y", "embedding"])
    n = len(table)
    emb = (
        np.stack([np.asarray(v, dtype=np.float32) for v in table.column("embedding")])
        if n
        else np.empty((0, 0), dtype=np.float32)
    )
    scores = _SCORES.get(slide_id)
    if scores is not None and n:
        merged = pd.DataFrame(
            {"x": np.asarray(table.column("x")), "y": np.asarray(table.column("y"))}
        ).merge(scores, on=["x", "y"], how="left")
        score = merged["cancer_overlap"].fillna(0.0).to_numpy(dtype=float)
    else:
        score = np.zeros(n)
    return slide_id, n, _arm_means(emb, score, k_values)


def run(roster_path: Path, tiles_dirs: list[Path], cfg: dict, out: Path, scores_table: Path | None, workers: int = 8) -> int:
    global _SCORES
    out.mkdir(parents=True, exist_ok=True)

    roster = pd.read_csv(roster_path)
    if "family" not in roster.columns:
        def canon(record) -> str:
            fam = re.sub(r"-\d+$", "", str(record))
            year, delim, number = fam.partition("/")
            return (
                f"{int(year)}/{int(number)}"
                if delim and year.isdigit() and number.isdigit()
                else fam
            )

        roster["family"] = roster["record_num"].map(canon)
    else:
        roster["family"] = roster["family"].astype(str)

    # train dirs use {slide_id}_embed.parquet, prepared val dirs use {slide_id}.parquet;
    # dedupe by slide id since both patterns can match the same file
    by_slide: dict[str, Path] = {}
    for d in tiles_dirs:
        for p in list(d.glob("*_embed.parquet")) + list(d.glob("*.parquet")):
            by_slide.setdefault(p.stem.removesuffix("_embed"), p)
    files = sorted(by_slide.values())
    if not files:
        raise SystemExit(f"No tile archives under {tiles_dirs}")
    if scores_table is None:
        raise SystemExit("Streaming mode requires --scores for the on-the-fly join")

    print(f"[stream] loading scores table {scores_table} ...")
    _SCORES = load_scores(scores_table)
    print(f"[stream] scores for {len(_SCORES)} slides; processing {len(files)} slides with {workers} workers")

    with mp.Pool(workers) as pool:
        results = pool.starmap(process_slide, [(str(p), cfg["k_values"]) for p in files], chunksize=4)

    # Assemble arms from the per-slide means (small: ~400 MB at most)
    arms: dict[str, list] = {}
    thin = {}
    for slide_id, n, means in results:
        if n < min(cfg["k_values"]):
            thin[slide_id] = n
        for label, (vec, count) in means.items():
            a = arms.setdefault(label, ([], [], []))
            a[0].append(slide_id)
            a[1].append(vec)
            a[2].append(count)
    arms = {
        label: (np.array(ids), np.array(np.stack(xs), dtype=np.float64), np.array(cs))
        for label, (ids, xs, cs) in arms.items()
    }

    no_score = [sid for sid, _, _ in results if sid not in _SCORES]
    if no_score:
        print(f"[WARN] {len(no_score)} slides have no cancer scores in the score table "
              f"(topK arms are arbitrary for them): {no_score[:5]} ...")

    missing = set(roster.slide_id) - {r[0] for r in results}
    if missing:
        raise SystemExit(f"{len(missing)} roster slides have no tile archive")

    print(f"[precondition] slides below min K: {len(thin)} {dict(list(thin.items())[:5])}")

    df = evaluate(arms, roster, cfg, out / "checkpoint")
    v = verdicts(df)

    df.to_csv(out / "results.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps({"config": cfg, "arms": list(arms), "verdicts": v, "threshold": SATURATION_DELTA}, indent=2)
    )
    print(df.to_string(index=False))
    print(json.dumps(v, indent=2))
    return 0


def self_test(tmp: Path) -> int:
    """Synthetic end-to-end run against the streaming path. Checks arm means
    match run_k_ladder.build_means on the same synthetic tiles."""
    from scripts.ml.run_k_ladder import build_means

    rng = np.random.default_rng(0)
    n_slides, dim = 40, 32
    tiles_dir, out, scores_dir = tmp / "tiles", tmp / "out", tmp / "scores"
    tiles_dir.mkdir(parents=True)
    scores_dir.mkdir(parents=True)
    rows, score_frames, slide_rows = [], [], []
    latent = rng.normal(0, 1.4, n_slides)
    for i in range(n_slides):
        n = 30 if i == 0 else int(rng.integers(150, 900))
        emb = rng.normal(0, 1, (n, dim)) + latent[i] * 0.05
        score = latent[i] * 0.3 + rng.normal(0, 1, n)
        sid, shash = f"S{i:03d}", f"hash{i}"
        # streaming input format: _embed.parquet without score column
        pd.DataFrame({"x": np.arange(n), "y": np.zeros(n), "embedding": list(emb)}).to_parquet(
            tiles_dir / f"{sid}_embed.parquet"
        )
        score_frames.append(pd.DataFrame({"slide_id": shash, "x": np.arange(n), "y": np.zeros(n), "cancer_overlap": score}))
        slide_rows.append({"id": shash, "path": f"/data/{sid}.svs"})
        rows.append({
            "slide_id": sid,
            "split": "train" if i < 30 else "val",
            "record_num": f"R{i // 3}",
            "mammaprint_index": latent[i] + rng.normal(0, 0.5),
        })
    pd.DataFrame(rows).to_csv(tmp / "roster.csv", index=False)
    pd.concat(score_frames).to_parquet(scores_dir / "tiles.parquet")
    pd.DataFrame(slide_rows).to_parquet(scores_dir / "slides.parquet")

    cfg = {"k_values": [50, 100], "alpha": ALPHA, "heads": ["ridge"], "folds": FOLDS}
    rc = run(tmp / "roster.csv", [tiles_dir], cfg, out, scores_dir / "tiles.parquet", workers=2)
    assert rc == 0
    assert (out / "results.csv").exists()

    # Cross-check arm means against run_k_ladder.build_means on the same tiles
    scores = load_scores(scores_dir / "tiles.parquet")
    ref_tiles = {}
    for sid, g in scores.items():
        t = pq.read_table(tiles_dir / f"{sid}_embed.parquet", columns=["x", "y", "embedding"])
        n = len(t)
        emb = np.stack([np.asarray(v, dtype=np.float32) for v in t.column("embedding")])
        merged = pd.DataFrame({"x": np.asarray(t.column("x")), "y": np.asarray(t.column("y"))}).merge(
            g, on=["x", "y"], how="left"
        )
        ref_tiles[sid] = {"embedding": emb, "score": merged["cancer_overlap"].fillna(0.0).to_numpy(dtype=float)}
    ref_arms = build_means(ref_tiles, cfg)

    # Recompute streaming means the same way and compare against the reference
    _SCORES.clear()
    _SCORES.update(scores)
    stream_arms: dict = {}
    for p in sorted(tiles_dir.glob("*_embed.parquet")):
        sid, n, means = process_slide(str(p), cfg["k_values"])
        for label, (vec, count) in means.items():
            stream_arms.setdefault(label, {})[sid] = (vec, count)
    for label, per_slide in stream_arms.items():
        ref_ids, ref_X, ref_counts = ref_arms[label]
        for i, sid in enumerate(ref_ids):
            vec, count = per_slide[sid]
            assert count == ref_counts[i], f"{label}/{sid}: count {count} != {ref_counts[i]}"
            assert np.allclose(vec, ref_X[i], atol=1e-5), f"{label}/{sid}: mean mismatch"

    res = pd.read_csv(out / "results.csv")
    parent = res[(res["head"] == "ridge") & (res["arm"] == "parent")].iloc[0]
    top50 = res[(res["head"] == "ridge") & (res["arm"] == "top50")].iloc[0]
    assert int(parent["n_train"]) + int(parent["n_val"]) == n_slides
    assert int(top50["n_train"]) + int(top50["n_val"]) == n_slides - 1  # S000 has 30 < 50 tiles
    print("[self-test] streaming pipeline OK")
    return rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, help="k_ladder.yaml")
    ap.add_argument("--roster", type=Path)
    ap.add_argument("--tiles", type=Path, nargs="+", help="tile archive dirs (train and/or val)")
    ap.add_argument("--scores", type=Path, help="scores parquet for the on-the-fly join")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as td:
            raise SystemExit(self_test(Path(td)))

    cfg = yaml.safe_load(args.config.read_text())
    raise SystemExit(
        run(args.roster, args.tiles, {**cfg["experiment"], "draws": BOOTSTRAP_DRAWS}, args.out, args.scores, args.workers)
    )


if __name__ == "__main__":
    main()