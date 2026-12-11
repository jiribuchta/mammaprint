"""K-ladder experiment: performance vs number of tiles per slide (HYPOTHESIS_tile_count.md).

For each K in k_values the script builds paired arms from the SAME slide's tile archive:
  parent  = all tiles (E86 L2-CM5 baseline pooling)
  topK    = K tiles with the highest cancer score (cancer_overlap)
  randomK = K tiles drawn at random (count-matched control, RANDOM_REPS repeats)
Fits ridge (E86 closed-form) and logistic heads on family-purged grouped folds,
evaluates on the archived val split, and reports paired AUROC deltas with CIs.

Tile archives: one parquet per slide with columns x, y, embedding, score.
Roster: slide_id, split, mammaprint_index, family (or record_num -> family derived).

Usage:  python -m scripts.ml.run_k_ladder --config configs/experiment/k_ladder.yaml
        python -m scripts.ml.run_k_ladder --self-test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import multiprocessing as mp
from functools import partial

import numpy as np
import pandas as pd
import yaml

SEED = 42
ALPHA = 100.0
FOLDS = 5
BOOTSTRAP_DRAWS = 1000
SATURATION_DELTA = 0.005  # H1: first K whose AUROC gain over previous K is < this
RANDOM_REPS = 5
# Checkpoint format version. Scheme 1 keyed completed arms and val predictions by
# arm label only; with >1 head those keys collide (head 2 skips every arm, its CI
# block then sees an empty frame). Scheme 2 keys them per head. Scheme 3 invalidates
# every scheme-2 checkpoint: those predictions were fitted with the pre-fix label
# lookup (subset positions indexing full-roster arrays), so they are wrong
# regardless of format. The per-slide means cache is separate and stays valid.
CHECKPOINT_SCHEME = 3


# ---------------------------------------------------------------- folds (E86 conventions)

def purged_fit_mask(fam: np.ndarray, fit_idx: np.ndarray, assess_fams: set) -> np.ndarray:
    """Drop training slides that share a patient family with the assessment fold."""
    keep = np.ones(len(fit_idx), dtype=bool)
    for j, fi in enumerate(fit_idx):
        if fam[fi] in assess_fams:
            keep[j] = False
    return keep


def family_folds(fam: np.ndarray) -> np.ndarray:
    """Balanced group assignment: slides of one family always land in one fold."""
    groups: dict[str, list[int]] = {}
    for i, f in enumerate(fam):
        groups.setdefault(f, []).append(i)
    order = sorted(groups, key=lambda f: (-len(groups[f]), f))
    fold = np.zeros(len(fam), dtype=int)
    counts = np.zeros(FOLDS)
    for f in order:
        target = int(np.argmin(counts))
        for i in groups[f]:
            fold[i] = target
        counts[target] += len(groups[f])
    return fold


# ---------------------------------------------------------------- arms

def arm_indices(n: int, scores: np.ndarray, k: int, kind: str, rep: int) -> np.ndarray:
    """Deterministic tile indices for one (arm, K, rep)."""
    if kind == "top":
        return np.argsort(-scores, kind="stable")[:k]
    rng = np.random.default_rng(SEED + 1000 * rep)
    return rng.choice(n, size=k, replace=False)


def build_means(tiles: dict, cfg: dict) -> dict:
    """{arm_label: (slide_ids, X, counts)}; parent covers all slides, each K arm
    only covers slides with >= K tiles (paired comparisons use the same subset).
    Real L2 CM5 bags range 55..39481 tiles, so a global K drop would kill arms."""
    slide_ids = sorted(tiles)
    arms: dict[str, list] = {"parent": ([], [], [])}
    for s in slide_ids:
        t = tiles[s]
        n = t["embedding"].shape[0]
        arms["parent"][0].append(s)
        arms["parent"][1].append(t["embedding"].mean(0))
        arms["parent"][2].append(n)
        for k in cfg["k_values"]:
            if n < k:
                continue  # thin slide: excluded from this K's arms only
            for kind in ("top", "random"):
                for rep in range(RANDOM_REPS if kind == "random" else 1):
                    label = f"{kind}{k}" if kind == "top" else f"random{k}_r{rep}"
                    if label not in arms:
                        arms[label] = ([], [], [])
                    idx = arm_indices(n, t["score"], k, kind, rep)
                    arms[label][0].append(s)
                    arms[label][1].append(t["embedding"][idx].mean(0))
                    arms[label][2].append(int(len(idx)))
    return {
        label: (np.array(ids), np.array(np.stack(xs), dtype=np.float64), np.array(cs))
        for label, (ids, xs, cs) in arms.items()
    }


# ---------------------------------------------------------------- heads

def fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, head: str, alpha: float) -> np.ndarray:
    """One head, two inductive biases. ridge = E86 closed-form squared loss;
    logistic = sklearn log-odds boundary. C=1.0 is NOT comparable to alpha=100
    (different parameterizations); each head is compared only against its own
    parent, never across heads on the penalty scale."""
    if head == "ridge":
        w, b = ridge_fit(Xtr, ytr, alpha)
        return Xte @ w + b
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr)
    return clf.decision_function(Xte)


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge, identical conventions to E86 (centered loss)."""
    n, d = X.shape
    xm, ym = X.mean(0), y.mean()
    Xc = X - xm
    A = Xc.T @ Xc + alpha * np.eye(d)
    w = np.linalg.solve(A, Xc.T @ (y - ym))
    return w, float(ym - xm @ w)


# ---------------------------------------------------------------- metrics

def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC; NaN scores are dropped."""
    ok = np.isfinite(scores)
    s, y = scores[ok], labels[ok]
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def paired_delta_ci(a: np.ndarray, b: np.ndarray, labels: np.ndarray, draws: int = BOOTSTRAP_DRAWS) -> tuple:
    """Paired AUROC(a) - AUROC(b) with percentile bootstrap CI over slides."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, y = a[ok], b[ok], labels[ok]
    n = len(y)
    deltas = np.empty(draws)
    rng = np.random.default_rng(SEED)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        deltas[i] = auc(a[idx], y[idx]) - auc(b[idx], y[idx])
    return float(auc(a, y) - auc(b, y)), float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))


# ---------------------------------------------------------------- pipeline

def _fit_fold(args):
    """Helper for parallel fold fitting."""
    f, Xt, tr_labels, fold_a, fam_a, head, alpha = args
    assess = np.where(fold_a == f)[0]
    fit = np.where(fold_a != f)[0]
    if not len(assess) or not len(fit):
        return f, np.full(len(assess), np.nan)
    fit = fit[purged_fit_mask(fam_a, fit, set(fam_a[assess]))]
    if not len(fit):
        return f, np.full(len(assess), np.nan)
    preds = fit_predict(Xt[fit], tr_labels[fit], Xt[assess], head, alpha)
    return f, preds


def _fit_arm(args):
    """Helper for parallel arm evaluation (runs in worker process)."""
    label, (ids, X, counts), head, alpha, train_ids, val_ids, tpos, vpos, labels, idx, folds, fam_train, FOLDS, fpos = args

    pos = {s: i for i, s in enumerate(ids)}
    tr_ids = [s for s in ids if s in set(train_ids)]
    va_ids = [s for s in ids if s in vpos]
    tr_i = np.array([pos[s] for s in tr_ids])
    va_i = np.array([pos[s] for s in va_ids])
    Xt, Xv = X[tr_i], X[va_i]
    tr_tpos = np.array([tpos[s] for s in tr_ids])
    # labels/idx span the FULL roster, so slide->row lookups must go through fpos;
    # tpos/vpos are subset positions and only address the fold/family arrays.
    tr_labels = labels[[fpos[s] for s in tr_ids]]
    va_labels = labels[[fpos[s] for s in va_ids]]
    va_idx = idx[[fpos[s] for s in va_ids]]
    fold_a = folds[tr_tpos]
    fam_a = fam_train[tr_tpos]
    oof = np.full(len(tr_ids), np.nan)
    
    # Fit folds sequentially within each arm (avoid nested pools)
    for f in range(FOLDS):
        assess = np.where(fold_a == f)[0]
        fit = np.where(fold_a != f)[0]
        if not len(assess) or not len(fit):
            continue
        fit = fit[purged_fit_mask(fam_a, fit, set(fam_a[assess]))]
        if not len(fit):
            continue
        oof[assess] = fit_predict(Xt[fit], tr_labels[fit], Xt[assess], head, alpha)
    
    val_pred = fit_predict(Xt, tr_labels, Xv, head, alpha)
    ok = np.isfinite(oof)
    
    return {
        "head": head,
        "arm": label,
        "n_train": len(tr_ids),
        "n_val": len(va_ids),
        "oof_auc": auc(oof, tr_labels),
        "oof_mae": float(np.abs(oof[ok] - tr_labels[ok]).mean()) if ok.any() else np.nan,
        "val_auc": auc(val_pred, va_labels),
        "val_mae": float(np.abs(val_pred - va_idx).mean()),
    }, (va_ids, val_pred)


def evaluate(arms: dict, roster: pd.DataFrame, cfg: dict, checkpoint_dir: Optional[Path] = None) -> pd.DataFrame:
    """Per-arm slide subsets (a K arm only covers slides with >= K tiles);
    paired CIs always compare against the parent on the SAME val subset."""
    train = roster[roster.split == "train"].reset_index(drop=True)
    val = roster[roster.split == "val"].reset_index(drop=True)
    idx = roster["mammaprint_index"].to_numpy(dtype=float)
    labels = (idx >= 0).astype(int)  # E86 convention: sign of the index
    vpos = {s: i for i, s in enumerate(val.slide_id)}
    train_ids = train.slide_id.to_numpy()
    tpos = {s: i for i, s in enumerate(train_ids)}
    # Full-roster row per slide: labels/idx are roster-ordered, unlike tpos/vpos.
    fpos = {s: i for i, s in enumerate(roster.slide_id)}
    fam_train = train["family"].to_numpy()
    folds = family_folds(fam_train)

    rows = []
    val_preds: dict[str, tuple[list, np.ndarray]] = {}
    
    # Load checkpoint if exists
    completed_arms = set()
    if checkpoint_dir and (checkpoint_dir / "checkpoint.json").exists():
        import json
        checkpoint = json.loads((checkpoint_dir / "checkpoint.json").read_text())
        if checkpoint.get("scheme", 1) != CHECKPOINT_SCHEME:
            # Outdated scheme: cached predictions may predate a label-alignment or
            # keying fix and are not trustworthy. Refit; the expensive per-slide
            # means cache is stored separately and stays valid.
            print("[CHECKPOINT] checkpoint scheme outdated; ignoring and refitting")
        else:
            completed_arms = {tuple(a) for a in checkpoint.get("completed_arms", [])}
            if (checkpoint_dir / "partial_results.csv").exists():
                partial_df = pd.read_csv(checkpoint_dir / "partial_results.csv")
                rows = partial_df.to_dict("records")
            # CIs are recomputed for EVERY arm of a head after a resume, so the per-arm
            # val predictions must be restored too — metric rows alone are not enough.
            vp_dir = checkpoint_dir / "val_preds"
            if vp_dir.exists():
                for vp_file in sorted(vp_dir.glob("*/*.npz")):
                    with np.load(vp_file) as z:
                        val_preds[(vp_file.parent.name, vp_file.stem)] = (list(z["ids"]), z["pred"])
            # Completed arms without predictions cannot produce CIs on resume — refit.
            missing = [a for a in completed_arms if a not in val_preds]
            if missing:
                print(f"[CHECKPOINT] {len(missing)} completed arms have no saved "
                      f"predictions; ignoring checkpoint and refitting")
                completed_arms = set()
                rows = []
            elif completed_arms:
                print(f"[CHECKPOINT] Resuming from {len(completed_arms)} completed arms")
    
    for head in cfg.get("heads", ["ridge"]):
        # Prepare all arm arguments
        arm_args = []
        for label, (ids, X, counts) in arms.items():
            if (head, label) in completed_arms:
                continue  # Skip already completed arms (keyed per head)
            arm_args.append((
                label, (ids, X, counts), head, cfg["alpha"],
                train_ids, val.slide_id.to_numpy(), tpos, vpos, labels, idx, folds, fam_train, FOLDS, fpos
            ))
        
        # Process arms in batches to avoid OOM. Empty arm_args means a full resume:
        # no fitting, but the CI block below must still run from restored predictions.
        batch_size = 4  # Process 4 arms at a time
        for i in range(0, len(arm_args), batch_size):
            batch = arm_args[i:i + batch_size]
            print(f"[BATCH] Processing arms {i+1}-{min(i+batch_size, len(arm_args))}/{len(arm_args)}")
            
            # Parallelize across arms in this batch
            with mp.Pool(processes=min(len(batch), mp.cpu_count())) as pool:
                results = pool.map(_fit_arm, batch)
            
            for row_data, (va_ids, val_pred) in results:
                rows.append(row_data)
                val_preds[(head, row_data["arm"])] = (va_ids, val_pred)

                # Save checkpoint after each arm. Predictions are persisted BEFORE
                # the arm is marked complete: a kill between the two writes must
                # recompute the arm, never strand it "completed" without predictions.
                if checkpoint_dir:
                    import json
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    vp_dir = checkpoint_dir / "val_preds" / head
                    vp_dir.mkdir(parents=True, exist_ok=True)
                    vp_path = vp_dir / f"{row_data['arm']}.npz"
                    np.savez(f"{vp_path}.tmp", ids=np.asarray(va_ids), pred=np.asarray(val_pred))
                    os.replace(f"{vp_path}.tmp.npz", vp_path)
                    completed_arms.add((head, row_data["arm"]))
                    (checkpoint_dir / "checkpoint.json").write_text(json.dumps({
                        "scheme": CHECKPOINT_SCHEME,
                        "completed_arms": sorted(completed_arms),
                        "total_arms": len(arms) * len(cfg.get("heads", ["ridge"]))
                    }))
                    pd.DataFrame(rows).to_csv(checkpoint_dir / "partial_results.csv", index=False)
                    print(f"[CHECKPOINT] Saved arm {row_data['arm']} ({len(completed_arms)} completed)")

        # On resume, restored rows for an earlier head already carry CI columns (they
        # were written after that head's CI merge); drop them so the merge below
        # cannot produce delta_auroc_x/_y duplicates.
        ci_cols = ("delta_auroc", "ci_lo", "ci_hi")
        df_head = pd.DataFrame([{k: v for k, v in r.items() if k not in ci_cols}
                                for r in rows if r["head"] == head])
        rows = [r for r in rows if r["head"] != head]
        parent_ids, parent_pred = val_preds[(head, "parent")]
        p_pos = {s: i for i, s in enumerate(parent_ids)}
        rows_ci = []
        for label in df_head["arm"]:
            if label == "parent":
                rows_ci.append({"arm": label, "delta_auroc": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
                continue
            va_ids, pred = val_preds[(head, label)]
            sub = np.array([p_pos[s] for s in va_ids])
            sub_labels = labels[[fpos[s] for s in va_ids]]
            mean, lo, hi = paired_delta_ci(pred, parent_pred[sub], sub_labels)
            rows_ci.append({"arm": label, "delta_auroc": mean, "ci_lo": lo, "ci_hi": hi})
        rows += pd.DataFrame(rows_ci).merge(df_head, on="arm").to_dict("records")
    return pd.DataFrame(rows)


def verdicts(df: pd.DataFrame) -> dict:
    """Pre-registered decision rules from HYPOTHESIS_tile_count.md, per head."""
    out = {}
    for head in df["head"].unique():
        d = df[df["head"] == head]
        top = d[d.arm.str.startswith("top")].copy()
        top["K"] = top.arm.str.replace("top", "").astype(int)
        top = top.sort_values("K")
        ks = sorted(int(k) for k in top.K)
        first_sat = None
        for i in range(1, len(top)):
            if abs(top.val_auc.iloc[i] - top.val_auc.iloc[i - 1]) < SATURATION_DELTA:
                first_sat = int(top.K.iloc[i])
                break
        h2 = []
        for k in ks:
            t = d[d.arm == f"top{k}"]
            rs = d[d.arm.str.match(f"random{k}_r")]
            if len(t) and len(rs):
                h2.append((k, float(t.val_auc.iloc[0] - rs.val_auc.mean())))
        out[head] = {"h1_saturation_K": first_sat, "h2_top_minus_random": h2}
    return out


def load_tiles(tiles_dir: Path, scores_table_path: Optional[Path] = None) -> dict:
    """Load tile archives. If scores_table_path is provided, join scores on-the-fly
    from {slide_id}_embed.parquet files. Otherwise expect {slide_id}.parquet with scores."""
    import pyarrow.parquet as pq

    tiles = {}
    
    # Load scores table once if joining on-the-fly
    scores_df = None
    if scores_table_path:
        scores_df = pd.read_parquet(scores_table_path)
        # Build hash -> scores mapping
        slides_df = pd.read_parquet(scores_table_path.parent / "slides.parquet")
        hash_to_scores = {}
        for _, row in slides_df.iterrows():
            slide_id = Path(row.path).stem
            slide_hash = row.id
            slide_scores = scores_df[scores_df.slide_id == slide_hash]
            hash_to_scores[slide_id] = slide_scores
    
    # Find parquet files (either {slide_id}.parquet or {slide_id}_embed.parquet)
    parquet_files = list(tiles_dir.glob("*.parquet"))
    embed_files = [p for p in parquet_files if p.stem.endswith("_embed")]
    final_files = [p for p in parquet_files if not p.stem.endswith("_embed")]
    
    if final_files:
        # Use final files with scores already joined
        for p in sorted(final_files):
            table = pq.read_table(p, columns=["x", "y", "embedding", "score"])
            emb = (
                np.stack([np.asarray(v, dtype=np.float32) for v in table.column("embedding")])
                if len(table)
                else np.empty((0, 0), dtype=np.float32)
            )
            tiles[p.stem] = {
                "embedding": emb,
                "score": table.column("score").to_numpy(zero_copy_only=False).astype(float),
            }
    elif embed_files and scores_df is not None:
        # Join scores on-the-fly from _embed.parquet files
        for p in sorted(embed_files):
            slide_id = p.stem.replace("_embed", "")
            table = pq.read_table(p, columns=["x", "y", "embedding"])
            emb = (
                np.stack([np.asarray(v, dtype=np.float32) for v in table.column("embedding")])
                if len(table)
                else np.empty((0, 0), dtype=np.float32)
            )
            
            # Join scores
            embed_df = pd.DataFrame({"x": table.column("x").to_pylist(), "y": table.column("y").to_pylist()})
            slide_scores = hash_to_scores.get(slide_id)
            if slide_scores is not None:
                merged = embed_df.merge(slide_scores[["x", "y", "cancer_overlap"]], on=["x", "y"], how="left")
                scores = merged["cancer_overlap"].fillna(0.0).to_numpy().astype(float)
            else:
                scores = np.zeros(len(embed_df), dtype=float)
            
            tiles[slide_id] = {
                "embedding": emb,
                "score": scores,
            }
    else:
        raise SystemExit(f"No parquet tile archives under {tiles_dir} (or missing scores table)")
    
    if not tiles:
        raise SystemExit(f"No parquet tile archives under {tiles_dir}")
    return tiles


# ---------------------------------------------------------------- self-test

def self_test(tmp: Path) -> int:
    """Synthetic end-to-end run: pipeline mechanics, arm construction, verdicts.
    S000 is deliberately thin (30 tiles) to exercise per-K slide exclusion."""
    rng = np.random.default_rng(0)
    n_slides, dim = 60, 32
    tiles_dir, out = tmp / "tiles", tmp / "out"
    tiles_dir.mkdir(parents=True)
    rows = []
    latent = rng.normal(0, 1.4, n_slides)  # slide-level signal
    for i in range(n_slides):
        n = 30 if i == 0 else int(rng.integers(150, 900))
        emb = rng.normal(0, 1, (n, dim)) + latent[i] * 0.05
        score = latent[i] * 0.3 + rng.normal(0, 1, n)
        pd.DataFrame(
            {
                "x": np.arange(n),
                "y": np.zeros(n),
                "embedding": list(emb),
                "score": score,
            }
        ).to_parquet(tiles_dir / f"S{i:03d}.parquet")
        # Interleaved splits on purpose: subset positions then differ from
        # full-roster positions, which is what caught the label-lookup bug.
        rows.append(
            {
                "slide_id": f"S{i:03d}",
                "split": "val" if i % 4 == 0 else "train",
                "record_num": f"R{i // 3}",
                "mammaprint_index": latent[i] + rng.normal(0, 0.5),
            }
        )
    roster_path = tmp / "roster.csv"
    pd.DataFrame(rows).to_csv(roster_path, index=False)

    cfg = {"k_values": [50, 100, 200], "alpha": ALPHA, "heads": ["ridge", "logistic"], "folds": FOLDS}
    out.mkdir()
    rc = run(roster_path, tiles_dir, cfg, out)
    summary = json.loads((out / "summary.json").read_text())
    assert rc == 0
    assert (out / "results.csv").exists()
    assert len(summary["arms"]) == 1 + len(cfg["k_values"]) * (1 + RANDOM_REPS)
    assert set(summary["verdicts"]) == {"ridge", "logistic"}
    # thin slide must be excluded from K=50 arms but present in parent
    res = pd.read_csv(out / "results.csv")
    r = res[(res["head"] == "ridge") & (res["arm"] == "top50")].iloc[0]
    p = res[(res["head"] == "ridge") & (res["arm"] == "parent")].iloc[0]
    assert r["n_train"] + r["n_val"] == int(p["n_train"] + p["n_val"]) - 1
    # Misaligned label lookups would put the parent at chance on this synthetic signal.
    assert p["val_auc"] > 0.6, f"label alignment regressed: parent val_auc={p['val_auc']:.3f}"
    return rc


def run(roster_path: Path, tiles_dir: Path, cfg: dict, out: Path, scores_table: Optional[Path] = None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    roster = pd.read_csv(roster_path)
    if "family" not in roster.columns:
        # E86 roster has record_num only; family = canonical_family(record_num)
        # (scripts/ml/record_families.py: strip -N suffix, normalise YYYY/NNNNN).
        import re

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

    tiles = load_tiles(tiles_dir, scores_table)
    missing = set(roster.slide_id) - set(tiles)
    if missing:
        raise SystemExit(f"{len(missing)} roster slides have no tile archive")

    # precondition from the hypothesis doc: score histogram + thin-slide log
    all_scores = np.concatenate([t["score"] for t in tiles.values()])
    thin = {s: t["embedding"].shape[0] for s, t in tiles.items() if t["embedding"].shape[0] < min(cfg["k_values"])}
    print("[precondition] score quantiles:", np.round(np.quantile(all_scores, [0.05, 0.25, 0.5, 0.75, 0.95]), 3))
    print(f"[precondition] slides below min K: {len(thin)} {dict(list(thin.items())[:5])}")

    arms = build_means(tiles, cfg)
    
    # Use checkpoint directory for resumability
    checkpoint_dir = out / "checkpoint"
    df = evaluate(arms, roster, cfg, checkpoint_dir)
    v = verdicts(df)

    df.to_csv(out / "results.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps({"config": cfg, "arms": list(arms), "verdicts": v, "threshold": SATURATION_DELTA}, indent=2)
    )
    print(df.to_string(index=False))
    print(json.dumps(v, indent=2))
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, help="k_ladder.yaml")
    ap.add_argument("--roster", type=Path)
    ap.add_argument("--tiles", type=Path)
    ap.add_argument("--scores", type=Path, help="scores.parquet for on-the-fly join (optional)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as td:
            raise SystemExit(self_test(Path(td)))

    cfg = yaml.safe_load(args.config.read_text())
    raise SystemExit(run(args.roster, args.tiles, {**cfg["experiment"], "draws": BOOTSTRAP_DRAWS}, args.out, args.scores))


if __name__ == "__main__":
    main()