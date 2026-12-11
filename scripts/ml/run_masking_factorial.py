"""Masking factorial (A/B/C) + K-sweep on the verified l2 embedding caches.

HYPOTHESIS_tile_selection.md: tiles selected by cancer probability beat tiles
selected by tissue QC alone, at otherwise identical settings. One streaming
pass over BOTH caches builds every arm per slide, so all arms share slides and
the McNemar pairs are exact:

  parent          cancer-mask bag            (arm A, the hypothesis arm)
  tissue          all tissue tiles           (arm B, baseline)
  C_matched_r{s}  random tissue subsample of A's per-slide bag size (arm C:
                  size control — a real effect must survive matching bag sizes)
  top{k}          k cancer tiles by cancer_overlap   (K-sweep)
  rand{k}_r{s}    k random tissue tiles at the same k (size control per k)

Rules taken from the hypothesis doc:
  * >= 3 seeds (RANDOM_SEEDS) on every random arm; no cherry-picking of k.
  * thin slides are NOT excluded from a K arm: a slide with fewer than k tiles
    in the source uses all of its tiles and the true count is logged, because
    exclusion would change the cohort per K and break the paired test.
  * paired tests (McNemar on the shared val slides), not single-run claims.

Deliberate deviations from the hypothesis doc, both forced by what exists:
  * level l2, not l3 — the cluster score table (mou_2_224_cancer_mask) carries
    l2 coordinates, so the top-k cancer join is only possible at l2.
  * mean-probe heads (ridge/logistic on per-slide means), not end-to-end F1
    training — the colleague's v2 training pipeline is not on this machine.
    The A-vs-B-vs-C contrast does not depend on either choice; the absolute
    F1 numbers would.

Checkpointing follows run_k_ladder_streaming: per-slide npz (write-then-rename)
plus a run_key fingerprint that INCLUDES both cache dirs — v5's run_key omitted
the tile source, which is exactly the class of stale-cache bug we just fixed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.ml.run_k_ladder import arm_indices, evaluate
from scripts.ml.run_k_ladder_streaming import load_scores, load_slide_labels

K_VALUES = [100, 200, 300, 500, 1000]
RANDOM_SEEDS = 3
HEADS = ["ridge", "logistic"]
ALPHA = 100.0

# Set in the parent before the pool forks; workers inherit it copy-on-write.
_SCORES: dict = {}


def _load_emb(path: Path, slide_id: str) -> tuple[np.ndarray, np.ndarray | None]:
    """(embedding, score) for one cache file; score is None when the file is empty."""
    table = pq.read_table(path, columns=["x", "y", "embedding"])
    n = len(table)
    if n == 0:
        return np.empty((0, 0), dtype=np.float32), None
    emb = np.stack([np.asarray(v, dtype=np.float32) for v in table.column("embedding")])
    scores = _SCORES.get(slide_id)
    if scores is not None:
        merged = pd.DataFrame(
            {"x": np.asarray(table.column("x")), "y": np.asarray(table.column("y"))}
        ).merge(scores, on=["x", "y"], how="left")
        score = merged["cancer_overlap"].fillna(0.0).to_numpy(dtype=float)
    else:
        score = np.zeros(n)
    return emb, score


def process_slide(path_c: str, path_t: str, k_values, seeds, means_path: str) -> tuple:
    """Stream BOTH caches for one slide; checkpoint the arm means, return (slide_id, n_c, n_t)."""
    slide_id = Path(path_c).stem.removesuffix("_embed")
    emb_c, score_c = _load_emb(Path(path_c), slide_id)
    emb_t, _ = _load_emb(Path(path_t), slide_id)
    n_c, n_t = emb_c.shape[0], emb_t.shape[0]
    means: dict[str, tuple[np.ndarray, int]] = {}
    if n_c:
        means["parent"] = (emb_c.mean(0), n_c)
        for k in k_values:
            means[f"top{k}"] = (emb_c[arm_indices(n_c, score_c, min(k, n_c), "top", 0)].mean(0), min(k, n_c))
    if n_t:
        means["tissue"] = (emb_t.mean(0), n_t)
        for k in k_values:
            kk = min(k, n_t)
            for s in seeds:
                means[f"rand{k}_r{s}"] = (emb_t[arm_indices(n_t, None, kk, "random", s)].mean(0), kk)
    # Arm C: size-matched to A's actual bag, drawn from tissue tiles.
    if n_c and n_t:
        for s in seeds:
            kk = min(n_c, n_t)
            means[f"C_matched_r{s}"] = (emb_t[arm_indices(n_t, None, kk, "random", s)].mean(0), kk)
    # Write-then-rename: a killed worker can never leave a half checkpoint file.
    tmp = means_path + ".tmp"
    np.savez(
        tmp,
        n_cancer=np.int64(n_c),
        n_tissue=np.int64(n_t),
        **{arm: vec for arm, (vec, _) in means.items()},
        **{f"{arm}__count": np.int64(count) for arm, (_, count) in means.items()},
    )
    os.replace(f"{tmp}.npz", means_path)
    return slide_id, n_c, n_t, means


def _process_args(args: tuple) -> tuple:
    return process_slide(*args)


def mcnemar(pred_a: np.ndarray, pred_b: np.ndarray, label: np.ndarray) -> dict:
    """Paired binary test on shared val slides: decision rule is pred >= 0."""
    correct_a = (pred_a >= 0) == (label == 1)
    correct_b = (pred_b >= 0) == (label == 1)
    b01 = int((~correct_a & correct_b).sum())  # b right, a wrong
    b10 = int((correct_a & ~correct_b).sum())  # a right, b wrong
    from scipy.stats import binomtest

    p = float(binomtest(b01, b01 + b10, 0.5).pvalue) if (b01 + b10) else 1.0
    return {
        "acc_a": float(correct_a.mean()),
        "acc_b": float(correct_b.mean()),
        "b_wrong_a_right": b10,
        "a_wrong_b_right": b01,
        "p": p,
    }


def mcnemar_table(checkpoint_dir: Path, roster: pd.DataFrame) -> pd.DataFrame:
    """McNemar rows for the pre-registered pairs, read from saved val predictions."""
    idx = roster.set_index("slide_id")["mammaprint_index"]
    rows = []
    pairs = []
    for head in HEADS:
        for arm in ["tissue"] + [f"C_matched_r{s}" for s in range(RANDOM_SEEDS)]:
            pairs.append((head, "parent", arm))
        for k in K_VALUES:
            for s in range(RANDOM_SEEDS):
                pairs.append((head, f"top{k}", f"rand{k}_r{s}"))
    for head, arm_a, arm_b in pairs:
        path_a = checkpoint_dir / "val_preds" / head / f"{arm_a}.npz"
        path_b = checkpoint_dir / "val_preds" / head / f"{arm_b}.npz"
        if not (path_a.exists() and path_b.exists()):
            continue
        with np.load(path_a) as za, np.load(path_b) as zb:
            ids_a, pred_a = set(za["ids"]), za["pred"]
            ids_b, pred_b = set(zb["ids"]), zb["pred"]
        shared = sorted(ids_a & ids_b)
        if not shared:
            continue
        ia = [s for s in shared]
        pos_a = {s: i for i, s in enumerate(ids_a)}
        pos_b = {s: i for i, s in enumerate(ids_b)}
        label = idx.reindex(shared).to_numpy(dtype=float)
        res = mcnemar(pred_a[[pos_a[s] for s in ia]], pred_b[[pos_b[s] for s in ia]], label)
        rows.append({"head": head, "arm_a": arm_a, "arm_b": arm_b, "n": len(shared), **res})
    return pd.DataFrame(rows)


def run(roster_path: Path, cancer_dir: Path, tissue_dir: Path, cfg: dict, out: Path,
        scores_table: Path, workers: int = 8) -> int:
    global _SCORES
    out.mkdir(parents=True, exist_ok=True)

    roster = pd.read_csv(roster_path)
    if "family" not in roster.columns:
        import re

        def canon(record) -> str:
            fam = re.sub(r"-\d+$", "", str(record))
            year, delim, number = fam.partition("/")
            return f"{int(year)}/{int(number)}" if delim and year.isdigit() and number.isdigit() else fam

        roster["family"] = roster["record_num"].map(canon)
    else:
        roster["family"] = roster["family"].astype(str)
    if "mammaprint_index" not in roster.columns:
        labels_map = load_slide_labels(scores_table)
        joined = roster["slide_id"].map(labels_map)
        unlabeled = roster.loc[joined.isna(), "slide_id"].tolist()
        if unlabeled:
            raise SystemExit(f"{len(unlabeled)} roster slides have no label: {unlabeled[:10]}")
        roster["mammaprint_index"] = joined
        print(f"[labels] joined mammaprint_index for {len(roster)} roster slides")

    def cache_map(d: Path) -> dict[str, Path]:
        by_slide = {}
        for p in sorted(d.glob("*_embed.parquet")) + sorted(d.glob("*.parquet")):
            by_slide.setdefault(p.stem.removesuffix("_embed"), p)
        return by_slide

    map_c, map_t = cache_map(cancer_dir), cache_map(tissue_dir)
    shared_slides = sorted(set(roster.slide_id) & set(map_c) & set(map_t))
    missing = set(roster.slide_id) - set(shared_slides)
    if missing:
        raise SystemExit(f"{len(missing)} roster slides missing from a cache, e.g. {sorted(missing)[:5]}")

    # run_key fingerprints the tile SOURCES too (v5's run_key omitted them).
    run_key = json.dumps(
        {
            "cancer_dir": str(cancer_dir),
            "tissue_dir": str(tissue_dir),
            "k_values": sorted(cfg["k_values"]),
            "seeds": cfg["seeds"],
            "heads": cfg["heads"],
            "alpha": cfg["alpha"],
            "folds": 5,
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

    todo = []
    for sid in shared_slides:
        npz = ck_dir / "means" / f"{sid}.npz"
        if not npz.exists():
            todo.append((str(map_c[sid]), str(map_t[sid]), cfg["k_values"], cfg["seeds"], str(npz)))
    print(f"[stream] loading scores table {scores_table} ...")
    _SCORES = load_scores(scores_table)
    print(f"[stream] scores for {len(_SCORES)} slides; {len(shared_slides) - len(todo)} cached, "
          f"streaming {len(todo)} with {workers} workers")

    if todo:
        ck_dir.joinpath("means").mkdir(parents=True, exist_ok=True)
        with mp.Pool(workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(_process_args, todo, chunksize=4), start=1):
                if i % 100 == 0 or i == len(todo):
                    print(f"[stream] {i}/{len(todo)} slides done", flush=True)

    # Assemble arms from the per-slide checkpoints.
    arms: dict[str, list] = {}
    empty = []
    for npz in sorted((ck_dir / "means").glob("*.npz")):
        with np.load(npz) as z:
            n_c, n_t = int(z["n_cancer"]), int(z["n_tissue"])
            slide_id = npz.stem
            keys = [k for k in z.files if not k.startswith(("n_",)) and not k.endswith("__count")]
            if n_c == 0 and n_t == 0:
                empty.append(slide_id)
                continue
            for arm in keys:
                a = arms.setdefault(arm, ([], [], []))
                a[0].append(slide_id)
                a[1].append(z[arm])
                a[2].append(int(z[f"{arm}__count"]))
    if empty:
        print(f"[WARN] {len(empty)} slides have 0 tiles in both caches, excluded: {empty}")
    arms = {
        label: (np.array(ids), np.array(np.stack(xs), dtype=np.float64), np.array(cs))
        for label, (ids, xs, cs) in arms.items()
    }

    df = evaluate(arms, roster, cfg, ck_dir)
    mc = mcnemar_table(ck_dir, roster)
    mc.to_csv(out / "factorial_mcnemar.csv", index=False)
    df.to_csv(out / "results.csv", index=False)
    print(df[["head", "arm", "val_auc", "delta_auroc", "ci_lo", "ci_hi"]].to_string(index=False))
    if len(mc):
        print(mc.to_string(index=False))
    (out / "summary.json").write_text(json.dumps({"config": cfg, "arms": list(arms),
                                                  "mcnemar_rows": len(mc)}, indent=2))
    return 0


def self_test(tmp: Path) -> int:
    """Synthetic two-cache factorial. Cancer cache = tiles with score above a
    per-slide threshold (fewer tiles, signal-carrying); tissue = all tiles."""
    rng = np.random.default_rng(0)
    n_slides, dim = 40, 32
    cancer_dir, tissue_dir, out, scores_dir = tmp / "c", tmp / "t", tmp / "out", tmp / "scores"
    for d in (cancer_dir, tissue_dir, scores_dir):
        d.mkdir(parents=True)
    rows, score_frames, slide_rows = [], [], []
    latent = rng.normal(0, 1.4, n_slides)
    for i in range(n_slides):
        n_t = int(rng.integers(400, 900))
        score = latent[i] * 0.3 + rng.normal(0, 1, n_t)
        keep = score > np.quantile(score, 0.6 - 0.2 * (latent[i] > 0))
        emb_t = rng.normal(0, 1, (n_t, dim)) + latent[i] * 0.05
        sid, shash = f"S{i:03d}", f"hash{i}"
        pd.DataFrame({"x": np.arange(n_t), "y": np.zeros(n_t), "embedding": list(emb_t)}).to_parquet(
            tissue_dir / f"{sid}_embed.parquet")
        pd.DataFrame({"x": np.arange(n_t)[keep], "y": np.zeros(int(keep.sum())),
                      "embedding": list(emb_t[keep])}).to_parquet(cancer_dir / f"{sid}_embed.parquet")
        score_frames.append(pd.DataFrame({"slide_id": shash, "x": np.arange(n_t),
                                          "y": np.zeros(n_t), "cancer_overlap": score}))
        slide_rows.append({"id": shash, "path": f"/data/{sid}.svs", "mammaprint_index": latent[i] + rng.normal(0, 0.5)})
        rows.append({"slide_id": sid, "split": "val" if i % 3 == 0 else "train",
                     "record_num": f"R{i // 3}", "fold": i % 5})
    pd.DataFrame(rows).to_csv(tmp / "roster.csv", index=False)
    pd.concat(score_frames).to_parquet(scores_dir / "tiles.parquet")
    pd.DataFrame(slide_rows).to_parquet(scores_dir / "slides.parquet")

    cfg = {"k_values": K_VALUES, "seeds": list(range(RANDOM_SEEDS)), "heads": HEADS, "alpha": ALPHA}
    rc = run(tmp / "roster.csv", cancer_dir, tissue_dir, cfg, out, scores_dir / "tiles.parquet", workers=2)
    assert rc == 0
    res = pd.read_csv(out / "results.csv")
    parent = res[(res["head"] == "ridge") & (res["arm"] == "parent")].iloc[0]
    assert parent["val_auc"] > 0.6, f"label alignment regressed: parent val_auc={parent['val_auc']:.3f}"
    # Arm C must carry A's bag size, not a fixed K.
    with np.load(out / "checkpoint" / "means" / "S001.npz") as z:
        assert int(z["C_matched_r0__count"]) == int(z["parent__count"])
        assert int(z["top1000__count"]) == int(z["parent__count"])  # thin cancer bag uses all tiles
    assert (out / "factorial_mcnemar.csv").exists()
    mc = pd.read_csv(out / "factorial_mcnemar.csv")
    assert {"head", "arm_a", "arm_b", "p"} <= set(mc.columns) and len(mc) > 0
    print("[self-test] masking factorial OK")
    return rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--roster", type=Path)
    ap.add_argument("--cancer", type=Path, help="l2_cancer_mask_embed dir")
    ap.add_argument("--tissue", type=Path, help="l2_tissue_embed dir")
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.self_test:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            raise SystemExit(self_test(Path(td)))
    cfg = {"k_values": K_VALUES, "seeds": list(range(RANDOM_SEEDS)), "heads": HEADS, "alpha": ALPHA}
    raise SystemExit(run(args.roster, args.cancer, args.tissue, cfg, args.out, args.scores, args.workers))


if __name__ == "__main__":
    main()