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
import os
import re
import shutil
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
    SEED,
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


def load_slide_labels(scores_table: Path) -> dict[str, float]:
    """slide_id -> mammaprint_index from slides.parquet (the roster carries no labels).

    Verified 2026-12 against optimalization/data_mapping.csv: identical 2042 slides,
    max |label diff| = 0, so this table is an authoritative label source on the cluster.
    """
    slides_path = scores_table.parent / "slides.parquet"
    slides_df = pd.read_parquet(slides_path)
    if "mammaprint_index" not in slides_df.columns:
        raise SystemExit(f"{slides_path} has no mammaprint_index column — cannot label the roster")
    return {Path(row.path).stem: float(row.mammaprint_index) for _, row in slides_df.iterrows()}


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


def process_slide(path: str, k_values, means_path: str | None = None) -> tuple:
    """Load ONE slide's tiles from disk, join scores, return arm means. ~80 MB peak.

    With means_path, the arm means are checkpointed to that .npz so a later crash
    does not waste the streaming pass on resubmission.
    """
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
    means = _arm_means(emb, score, k_values)
    if means_path:
        tmp = means_path + ".tmp"
        # np.savez appends ".npz" when the name lacks it -> write-then-rename keeps
        # the checkpoint path atomic (a killed worker can never leave a half file).
        np.savez(
            tmp,
            n=np.int64(n),
            **{arm: vec for arm, (vec, _) in means.items()},
            **{f"{arm}__count": np.int64(count) for arm, (_, count) in means.items()},
        )
        os.replace(f"{tmp}.npz", means_path)
    return slide_id, n, means


def _process_slide_args(args: tuple) -> tuple:
    """imap_unordered passes one item per call; unwrap the (path, k_values, means) tuple."""
    return process_slide(*args)


def _load_means_npz(path: Path) -> tuple[str, int, dict]:
    with np.load(path) as z:
        n = int(z["n"])
        means = {
            key: (z[key], int(z[f"{key}__count"]))
            for key in z.files
            if key != "n" and not key.endswith("__count")
        }
    return path.stem, n, means


def run(roster_path: Path, tiles_dirs: list[Path], cfg: dict, out: Path, scores_table: Path | None, workers: int = 8) -> int:
    global _SCORES
    out.mkdir(parents=True, exist_ok=True)

    roster = pd.read_csv(roster_path)
    if scores_table is None:
        raise SystemExit("Streaming mode requires --scores for the on-the-fly join")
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

    # The roster carries no labels; evaluate() needs mammaprint_index. Join it from
    # slides.parquet (same source data_mapping.csv was verified against) BEFORE the
    # streaming pass so a coverage gap fails in seconds, not after ~22 min.
    if "mammaprint_index" not in roster.columns:
        labels = load_slide_labels(scores_table)
        joined = roster["slide_id"].map(labels)
        unlabeled = roster.loc[joined.isna(), "slide_id"].tolist()
        if unlabeled:
            raise SystemExit(
                f"{len(unlabeled)} roster slides have no mammaprint_index in "
                f"{scores_table.parent / 'slides.parquet'}: {unlabeled[:10]}"
                f"{' ...' if len(unlabeled) > 10 else ''}"
            )
        roster["mammaprint_index"] = joined
        print(f"[labels] joined mammaprint_index for {len(roster)} roster slides")

    # train dirs use {slide_id}_embed.parquet, prepared val dirs use {slide_id}.parquet;
    # dedupe by slide id since both patterns can match the same file
    by_slide: dict[str, Path] = {}
    for d in tiles_dirs:
        for p in list(d.glob("*_embed.parquet")) + list(d.glob("*.parquet")):
            by_slide.setdefault(p.stem.removesuffix("_embed"), p)
    files = sorted(by_slide.values())
    if not files:
        raise SystemExit(f"No tile archives under {tiles_dirs}")

    # Checkpoint layout: out/checkpoint/{run_manifest.json, means/*.npz} plus the
    # arm-level checkpoint.json written by evaluate(). One fingerprint guards both:
    # if the run config changes, stale means AND stale arm results are cleared.
    run_key = json.dumps(
        {
            "k_values": sorted(cfg["k_values"]),
            "random_reps": RANDOM_REPS,
            "seed": SEED,
            "heads": cfg.get("heads", ["ridge"]),
            "alpha": cfg["alpha"],
            "folds": cfg["folds"],
        },
        sort_keys=True,
    )
    ck_dir = out / "checkpoint"
    manifest_path = ck_dir / "run_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()).get("run_key") != run_key:
            print(f"[cache] run config changed; clearing {ck_dir}")
            shutil.rmtree(ck_dir, ignore_errors=True)
    if not manifest_path.exists():
        ck_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"run_key": run_key}, indent=2))
    means_dir = ck_dir / "means"
    means_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for slide_id, p in sorted(by_slide.items()):
        means_path = means_dir / f"{slide_id}.npz"
        if not means_path.exists():
            todo.append((str(p), cfg["k_values"], str(means_path)))

    print(f"[stream] loading scores table {scores_table} ...")
    _SCORES = load_scores(scores_table)
    print(f"[stream] scores for {len(_SCORES)} slides; {len(files) - len(todo)} cached, "
          f"streaming {len(todo)} with {workers} workers")

    with mp.Pool(workers) as pool:
        for i, _ in enumerate(
            pool.imap_unordered(_process_slide_args, todo, chunksize=4), start=1
        ):
            if i % 100 == 0 or i == len(todo):
                print(f"[stream] {i}/{len(todo)} slides done", flush=True)

    # Assemble arms from the per-slide checkpoint files (covers fresh + resumed slides)
    arms: dict[str, list] = {}
    thin = {}
    slide_ids: list[str] = []
    empty_slides: list[str] = []
    for means_file in sorted(means_dir.glob("*.npz")):
        slide_id, n, means = _load_means_npz(means_file)
        slide_ids.append(slide_id)
        if n < min(cfg["k_values"]):
            thin[slide_id] = n
        if n == 0:
            # Source parquet has 0 rows: its parent mean is shape (0,) while every real
            # slide is (dim,), and np.stack below crashes on the mismatch. The slide has
            # no tiles, so drop it from every arm; slide_ids still records that its
            # archive was seen, keeping the roster coverage check below valid.
            empty_slides.append(slide_id)
            continue
        for label, (vec, count) in means.items():
            a = arms.setdefault(label, ([], [], []))
            a[0].append(slide_id)
            a[1].append(vec)
            a[2].append(count)
    arms = {
        label: (np.array(ids), np.array(np.stack(xs), dtype=np.float64), np.array(cs))
        for label, (ids, xs, cs) in arms.items()
    }

    no_score = [sid for sid in slide_ids if sid not in _SCORES]
    if no_score:
        print(f"[WARN] {len(no_score)} slides have no cancer scores in the score table "
              f"(topK arms are arbitrary for them): {no_score[:5]} ...")

    missing = set(roster.slide_id) - set(slide_ids)
    if missing:
        raise SystemExit(f"{len(missing)} roster slides have no tile archive")

    if empty_slides:
        print(f"[WARN] {len(empty_slides)} slides have 0 tiles in the source archive and "
              f"are excluded from all arms: {empty_slides}")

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
        # real slides.parquet shape: labels live HERE, not in the roster
        slide_rows.append({"id": shash, "path": f"/data/{sid}.svs", "label": latent[i] + rng.normal(0, 0.5)})
        # Interleaved splits on purpose: subset positions then differ from
        # full-roster positions, which is what caught the label-lookup bug.
        rows.append({
            "slide_id": sid,
            "split": "val" if i % 3 == 0 else "train",
            "record_num": f"R{i // 3}",
            "fold": i % FOLDS,
        })
    # A 0-tile slide: the production caches (l2_cancer_mask_embed) contained 2 such
    # slides whose (0,) parent vectors crashed np.stack in the arm assembly. It must
    # stream + checkpoint like any slide, then be excluded from every arm. It has no
    # score rows, so the reference dict below (built from the score table) skips it.
    import pyarrow as pa

    pq.write_table(
        pa.table(
            {
                "x": pa.array([], type=pa.int64()),
                "y": pa.array([], type=pa.int64()),
                "embedding": pa.array([], type=pa.list_(pa.float32())),
            }
        ),
        tiles_dir / "S040_embed.parquet",
    )
    rows.append({"slide_id": "S040", "split": "train", "record_num": "R99", "fold": 0})
    slide_rows.append({"id": "hash40", "path": "/data/S040.svs", "label": 0.3})

    pd.DataFrame(rows).to_csv(tmp / "roster.csv", index=False)
    pd.concat(score_frames).to_parquet(scores_dir / "tiles.parquet")
    slides_synth = pd.DataFrame(slide_rows).rename(columns={"label": "mammaprint_index"})
    slides_synth.to_parquet(scores_dir / "slides.parquet")

    cfg = {"k_values": [50, 100], "alpha": ALPHA, "heads": ["ridge"], "folds": FOLDS}
    rc = run(tmp / "roster.csv", [tiles_dir], cfg, out, scores_dir / "tiles.parquet", workers=2)
    assert rc == 0
    assert (out / "results.csv").exists()

    # The roster has no label column — run() must have joined it from slides.parquet
    joined = load_slide_labels(scores_dir / "tiles.parquet")
    expected = pd.DataFrame(slide_rows).set_index("path")["label"]
    assert set(joined) == {f"S{i:03d}" for i in range(n_slides)} | {"S040"}
    for i in range(n_slides):
        assert abs(joined[f"S{i:03d}"] - expected[f"/data/S{i:03d}.svs"]) < 1e-12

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
    # Misaligned label lookups would put the parent at chance on this synthetic signal.
    assert parent["val_auc"] > 0.6, f"label alignment regressed: parent val_auc={parent['val_auc']:.3f}"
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