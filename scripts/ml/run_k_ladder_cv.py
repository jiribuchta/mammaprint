"""K-ladder under the full-cohort 5-fold CV protocol (PREREGISTRATION_k_ladder_cv.md).

Re-estimates the tile-count dose-response (HYPOTHESIS_tile_count.md) under the
exact protocol of lever E (masking contrast): the same 2040 paired slides, the
same seed-0 slide-level folds (loaded from the lever-E OOF npz, not re-drawn),
the same heads (centered closed-form ridge alpha=1, logistic C=1), and the same
paired bootstrap (2000 reps, percentile CI; each test draws from a fresh
seed-0 stream, unlike lever E's one-stream convention -- the statistic and its
null are identical, only the draw sequence differs).

Arm means are REUSED from the v5 streaming checkpoint: arm construction is a
protocol-independent function of (tile archive, score table, k_values, reps,
seed 42), so nothing is re-streamed from the ~242 GB of tile caches and the
random-K draws keep their v5 seed-42 lineage.

Per-K cohorts: a K arm covers only slides with >= K tiles (v5 build_means
convention); every contrast for a given K is paired within that K's cohort.
Arm slide sets are intersected with the lever-E cohort, which may be smaller
than the cache (the two zero-row cancer slides are excluded from lever E).

Confirmatory family: 16 tests = 2 stacks x 2 heads x 4 K of
delta = AUROC(topK) - mean_j AUROC(randomK_rj), Holm step-down; a cell is
"H2 confirmed" only with Holm p < 0.05 and delta > +0.005. K* is a descriptive
increment rule: the first K whose top-K AUROC increment over the previous K
has |delta| < 0.005 (the run_k_ladder.verdicts criterion).

Consistency gate: the cancer parent arm under ridge alpha=1 must reproduce
lever E's virchow2/ridge cancer OOF AUROC (recomputed from the lever-E OOF npz)
within 0.005, or the run fails -- that cell is the same computation by
construction, so divergence means the reused means or loaded folds are wrong.

Usage:  python -m scripts.ml.run_k_ladder_cv --out /mnt/projects/mammaprint/k_ladder_cv/results
        python -m scripts.ml.run_k_ladder_cv --self-test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from scripts.ml.run_k_ladder import auc as auc_pairwise
from scripts.ml.run_k_ladder import fit_predict

FOLDS = 5
SEED = 0  # bootstrap only; folds are loaded from the lever-E npz
K_VALUES = [100, 300, 1000, 3000]
RANDOM_REPS = 5
BOOTSTRAP_REPS = 2000
ALPHA = 1.0
HEADS = ("ridge", "logistic")
SATURATION_DELTA = 0.005
H2_MARGIN = 0.005
STACKS = ("virchow2_cancer", "virchow2_tissue")

# Cluster paths (the self-test patches these plus K_VALUES/RANDOM_REPS/
# BOOTSTRAP_REPS; there is no CLI knob for the frozen K grid or seed).
V5_MEANS = {
    "virchow2_cancer": "/mnt/projects/mammaprint/k_ladder_results_v5_cancer/checkpoint/means",
    "virchow2_tissue": "/mnt/projects/mammaprint/k_ladder_results_v5_tissue/checkpoint/means",
}
MASK_CV_RESULTS = "/mnt/projects/mammaprint/mask_cv/results"
MAPPING = "/mnt/projects/mammaprint/data_mapping.csv"
GATE_TOLERANCE = 0.005


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC via average ranks; equals run_k_ladder.auc (pairwise,
    0.5 credit for ties) but O(n log n), which the ~10^6 bootstrap draws need."""
    ok = np.isfinite(scores)
    s, y = scores[ok], labels[ok]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if not n_pos or not n_neg:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def paired_ci(a: np.ndarray, b: np.ndarray, labels: np.ndarray) -> tuple:
    """Paired AUROC(a) - AUROC(b): fresh seed-0 slide bootstrap, percentile CI,
    two-sided p (lever E convention). Inputs must already be restricted to the
    same (paired) slide set."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, y = a[ok], b[ok], labels[ok]
    n = len(y)
    idx = np.random.default_rng(SEED).integers(0, n, size=(BOOTSTRAP_REPS, n))
    deltas = np.empty(BOOTSTRAP_REPS)
    for i in range(BOOTSTRAP_REPS):
        ii = idx[i]
        deltas[i] = auc(a[ii], y[ii]) - auc(b[ii], y[ii])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = float(2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return float(auc(a, y) - auc(b, y)), float(lo), float(hi), p


def load_v5_means(dir_path: str | Path) -> dict:
    """{arm_label: {slide_stem: mean_vector}} from the v5 checkpoint npz files.

    npz schema per slide: n, parent (2560,), top{K} (2560,), random{K}_r{rep}
    (2560,), plus <arm>__count integers. Zero-row slides (the two known cancer
    cache defects) are skipped."""
    arms: dict[str, dict[str, np.ndarray]] = {}
    for f in sorted(Path(dir_path).glob("*.npz")):
        with np.load(f) as z:
            if int(z["n"]) == 0:
                continue
            for key in z.files:
                if key == "n" or key.endswith("__count"):
                    continue
                arms.setdefault(key, {})[f.stem] = z[key]
    return arms


def check_gate(value: float, reference: float, tol: float) -> None:
    if not abs(value - reference) <= tol:
        raise SystemExit(f"consistency gate failed: cancer parent ridge AUROC {value:.4f} "
                         f"!= lever E {reference:.4f} (tol {tol})")


def arm_K(label: str) -> int:
    """K encoded in an arm label: 'top300' -> 300, 'random1000_r2' -> 1000, parent -> 0."""
    if label == "parent":
        return 0
    return int(label.removeprefix("top").removeprefix("random").split("_")[0])


def run_stack(stack: str, arms: dict, cohort: list[str], fold: np.ndarray,
              labels: np.ndarray, out: Path) -> tuple[pd.DataFrame, dict]:
    """Fit every arm of one stack under the loaded folds; return (arm rows, OOF store)."""
    pos = {s: i for i, s in enumerate(cohort)}
    rows: list[dict] = []
    oof_store: dict[tuple, np.ndarray] = {}

    for head in HEADS:
        ordered = ["parent"] + sorted(l for l in arms if l != "parent")
        for label in ordered:
            # Intersect with the cohort: the cache can hold slides lever E dropped.
            slide_ids = sorted(set(arms[label]) & pos.keys())
            idx = np.array([pos[s] for s in slide_ids])
            X = np.stack([arms[label][s].astype(np.float64) for s in slide_ids])
            y_arm, fold_arm = labels[idx], fold[idx]
            oof = np.full(len(cohort), np.nan)
            for k in range(FOLDS):
                assess = fold_arm == k
                oof[idx[assess]] = fit_predict(X[~assess], y_arm[~assess],
                                               X[assess], head, ALPHA)
            oof_store[(head, label)] = oof

            if label == "parent":
                delta, lo, hi, p = 0.0, 0.0, 0.0, 1.0
            else:
                delta, lo, hi, p = paired_ci(oof[idx], oof_store[(head, "parent")][idx], y_arm)
            rows.append({
                "stack": stack, "head": head, "arm": label, "K": arm_K(label),
                "n_cohort": len(idx), "oof_auroc": round(auc(oof, labels), 4),
                "delta_vs_parent": round(delta, 4),
                "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "p_vs_parent": round(p, 4),
            })
            print(f"[{stack}/{head}] {label}: n={len(idx)} auroc={auc(oof, labels):.4f} "
                  f"delta_parent={delta:+.4f} [{lo:+.4f},{hi:+.4f}]", flush=True)

        np.savez(out / f"oof_preds_{stack}_{head}.npz",
                 stems=np.array(cohort), fold=fold, y=labels,
                 **{label: oof_store[(head, label)] for label in ordered})
    return pd.DataFrame(rows), oof_store


def h2_tests(stack: str, arms: dict, oof_store: dict, cohort: list[str],
             fold: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Per (head, K): delta = AUROC(topK) - mean_j AUROC(randomK_rj); one paired
    bootstrap where every draw recomputes top + all reps on the same resample."""
    pos = {s: i for i, s in enumerate(cohort)}
    rows = []
    for head in HEADS:
        for k in K_VALUES:
            top_id, rep_ids = f"top{k}", [f"random{k}_r{r}" for r in range(RANDOM_REPS)]
            if top_id not in arms or any(r not in arms for r in rep_ids):
                continue  # K beyond every slide's tile count: no arm exists
            slide_ids = sorted(set(arms[top_id]) & pos.keys())  # shared n >= K cohort
            idx = np.array([pos[s] for s in slide_ids])
            y, fold_arm = labels[idx], fold[idx]
            a_top = oof_store[(head, top_id)][idx]
            reps = [oof_store[(head, r)][idx] for r in rep_ids]
            ok = np.isfinite(a_top)
            for r in reps:
                ok &= np.isfinite(r)
            a, yk, fb = a_top[ok], y[ok], fold_arm[ok]
            b = np.vstack([r[ok] for r in reps])

            idx_boot = np.random.default_rng(SEED).integers(0, len(yk),
                                                            size=(BOOTSTRAP_REPS, len(yk)))
            deltas = np.empty(BOOTSTRAP_REPS)
            for i in range(BOOTSTRAP_REPS):
                ii = idx_boot[i]
                deltas[i] = auc(a[ii], yk[ii]) - np.mean([auc(b[j, ii], yk[ii])
                                                          for j in range(RANDOM_REPS)])
            lo, hi = np.percentile(deltas, [2.5, 97.5])
            p = float(2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
            point = float(auc(a, yk) - np.mean([auc(r, yk) for r in reps]))
            fold_deltas = [
                round(float(auc(a[fb == f], yk[fb == f])
                            - np.mean([auc(r[fb == f], yk[fb == f]) for r in reps])), 4)
                for f in range(FOLDS)
            ]
            rows.append({
                "stack": stack, "head": head, "K": k, "n_cohort": int(len(yk)),
                "auroc_top": round(float(auc(a, yk)), 4),
                "auroc_random_mean": round(float(np.mean([auc(r, yk) for r in reps])), 4),
                "delta": round(point, 4), "ci95_lo": round(float(lo), 4),
                "ci95_hi": round(float(hi), 4), "p_raw": round(p, 4),
                "fold_deltas": fold_deltas,
            })
            print(f"[{stack}/{head}] H2 K={k}: n={len(yk)} delta={point:+.4f} "
                  f"[{lo:+.4f},{hi:+.4f}] p={p:.3f}", flush=True)
    return rows


def verdicts(arm_rows: pd.DataFrame, test_rows: pd.DataFrame) -> dict:
    """K* increment rule per (stack, head) + H2 confirmation summary."""
    out = {}
    for stack in STACKS:
        out[stack] = {}
        for head in HEADS:
            # ["stack"]/["head"]: attribute access would hit DataFrame methods
            top = arm_rows[(arm_rows["stack"] == stack) & (arm_rows["head"] == head)
                           & (arm_rows["arm"].str.startswith("top"))].sort_values("K")
            first_sat, increments = None, []
            for i in range(1, len(top)):
                inc = float(top.oof_auroc.iloc[i] - top.oof_auroc.iloc[i - 1])
                increments.append({"K": int(top.K.iloc[i]), "increment": round(inc, 4)})
                if abs(inc) < SATURATION_DELTA and first_sat is None:
                    first_sat = int(top.K.iloc[i])
            t = test_rows[(test_rows["stack"] == stack) & (test_rows["head"] == head)]
            confirmed = t[(t.p_holm < 0.05) & (t.delta > H2_MARGIN)] if len(t) else t
            out[stack][head] = {
                "k_star": first_sat,
                "increments": increments,
                "h2_confirmed_at_K": sorted(int(k) for k in confirmed.K),
            }
    return out


def run_pipeline(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    # --- cohort + folds, loaded from lever E (never re-drawn) ---
    with np.load(f"{MASK_CV_RESULTS}/oof_preds_virchow2_ridge.npz") as z:
        stems = [str(s) for s in z["stems"]]
        fold, y = z["fold"], z["y"]
        gate_ref = float(auc(z["cancer"], y))  # lever E's virchow2/ridge cancer cell
    with np.load(f"{MASK_CV_RESULTS}/oof_preds_h1_ridge.npz") as z2:
        if [str(s) for s in z2["stems"]] != stems or not np.array_equal(z2["fold"], fold):
            raise SystemExit("lever-E h1 and virchow2 OOF npz disagree on cohort/folds")

    mapping = pd.read_csv(MAPPING)
    label_by_stem = {Path(p).stem: int(v >= 0)  # run_masking_cv convention
                     for p, v in zip(mapping["path"], mapping["mammaprint_index"])}
    labels = np.array([label_by_stem[s] for s in stems])
    if not np.array_equal(labels, y):
        raise SystemExit("labels from data_mapping.csv disagree with the lever-E npz")

    per_stack: dict[str, dict] = {}
    for stack in STACKS:
        arms = load_v5_means(V5_MEANS[stack])
        if "parent" not in arms:
            raise SystemExit(f"{stack}: no 'parent' arm in the v5 checkpoint")
        missing = [s for s in stems if s not in arms["parent"]]
        if missing:
            raise SystemExit(f"{stack}: {len(missing)} cohort slides absent from the "
                             f"v5 checkpoint: {missing[:5]}")
        per_stack[stack] = arms

    # --- fits + confirmatory tests ---
    arm_frames, test_frames = [], []
    for stack in STACKS:
        arm_rows, oof_store = run_stack(stack, per_stack[stack], stems, fold, labels, out)
        arm_frames.append(arm_rows)
        tests = h2_tests(stack, per_stack[stack], oof_store, stems, fold, labels)
        if tests:
            test_frames.append(pd.DataFrame(tests))
    arm_rows = pd.concat(arm_frames, ignore_index=True)
    test_rows = pd.concat(test_frames, ignore_index=True) if test_frames else pd.DataFrame()

    # --- consistency gate vs lever E's virchow2/ridge cancer cell ---
    gate_val = float(arm_rows[(arm_rows["stack"] == STACKS[0]) & (arm_rows["head"] == "ridge")
                              & (arm_rows["arm"] == "parent")].oof_auroc.iloc[0])
    check_gate(gate_val, gate_ref, GATE_TOLERANCE)
    print(f"[gate] cancer parent ridge AUROC {gate_val:.4f} vs lever E {gate_ref:.4f} "
          f"(tol {GATE_TOLERANCE})")

    # --- Holm step-down across the confirmatory H2 family ---
    if len(test_rows):
        m = len(test_rows)
        order = test_rows.p_raw.sort_values(kind="stable").index
        adj = np.minimum(np.maximum.accumulate(
            test_rows.loc[order, "p_raw"].to_numpy() * (m - np.arange(m))), 1.0)
        test_rows["p_holm"] = np.nan
        test_rows.loc[order, "p_holm"] = adj
        test_rows.to_csv(out / "tests.csv", index=False)

    arm_rows.to_csv(out / "results.csv", index=False)
    summary = {
        "config": {"k_values": K_VALUES, "random_reps": RANDOM_REPS, "alpha": ALPHA,
                   "heads": list(HEADS), "folds": FOLDS, "bootstrap_reps": BOOTSTRAP_REPS,
                   "seed": SEED, "h2_margin": H2_MARGIN,
                   "saturation_delta": SATURATION_DELTA},
        "cohort_n": len(stems),
        "gate": {"cancer_parent_ridge_auroc": round(gate_val, 4),
                 "lever_e_auroc": round(gate_ref, 4), "tolerance": GATE_TOLERANCE},
        "verdicts": verdicts(arm_rows, test_rows),
        "notes": "folds/labels loaded from the lever-E OOF npz (never re-drawn); arm means "
                 "reused from the v5 checkpoint (seed-42 lineage); see "
                 "PREREGISTRATION_k_ladder_cv.md",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out}/results.csv, {out}/tests.csv and {out}/summary.json")


def self_test(root: Path) -> int:
    """Synthetic end-to-end run: fake v5 checkpoint, fake lever-E npz, patched paths.

    Exercises: per-K thin-slide exclusion, zero-row cache skip, cohort/cache
    intersection, the rank-AUROC equivalence, the Holm machinery, and the gate.
    """
    global V5_MEANS, MASK_CV_RESULTS, MAPPING, K_VALUES, RANDOM_REPS
    global BOOTSTRAP_REPS, GATE_TOLERANCE
    rng = np.random.default_rng(0)
    n_slides, dim = 60, 16
    K_VALUES, RANDOM_REPS, BOOTSTRAP_REPS = [10, 20, 40], 2, 50
    GATE_TOLERANCE = 1.0  # synthetic lever-E preds are noise; only the call path is tested

    # Thin slides (25/15/8 tiles) exercise the per-K cohort rule; the last slide
    # is a zero-row cache defect (n=0) that load_v5_means must skip.
    counts = [25, 15, 8] + [int(rng.integers(100, 400))] * (n_slides - 4) + [0]
    n_tiles = {f"S{i:03d}": n for i, n in enumerate(counts)}
    values = rng.normal(scale=5, size=n_slides)
    pd.DataFrame({"path": [f"/data/S{i:03d}.mrxs" for i in range(n_slides)],
                  "mammaprint_index": values}).to_csv(root / "data_mapping.csv", index=False)

    # lever-E npz: cohort minus the zero-row slide, seed-0 folds, same labels
    stems = sorted(s for s, n in n_tiles.items() if n > 0)
    y = np.array([int(values[int(s[1:])] >= 0) for s in stems])
    fold = np.empty(len(stems), dtype=int)
    for k, part in enumerate(np.array_split(np.random.default_rng(0).permutation(len(stems)),
                                            FOLDS)):
        fold[part] = k
    mask_dir = root / "mask_cv"
    mask_dir.mkdir()
    for name in ("oof_preds_virchow2_ridge.npz", "oof_preds_h1_ridge.npz"):
        np.savez(mask_dir / name, stems=np.array(stems), fold=fold, y=y,
                 cancer=rng.normal(size=len(stems)), tissue=rng.normal(size=len(stems)))
    MASK_CV_RESULTS = str(mask_dir)
    MAPPING = str(root / "data_mapping.csv")

    # v5 checkpoint: one npz per slide per stack (the zero-row npz is written
    # too, so the skip path in load_v5_means is exercised).
    for stack in STACKS:
        d = root / f"v5_{stack.split('_')[1]}"
        d.mkdir()
        for sid, n in n_tiles.items():
            means = {"n": np.int64(n), "parent": rng.normal(size=dim),
                     "parent__count": np.int64(n)}
            for k in K_VALUES:
                if n >= k:
                    means[f"top{k}"] = rng.normal(size=dim)
                    means[f"top{k}__count"] = np.int64(k)
                    for r in range(RANDOM_REPS):
                        means[f"random{k}_r{r}"] = rng.normal(size=dim)
                        means[f"random{k}_r{r}__count"] = np.int64(k)
            np.savez(d / f"{sid}.npz", **means)
    V5_MEANS = {s: str(root / f"v5_{s.split('_')[1]}") for s in STACKS}

    out = root / "out"
    run_pipeline(out)

    res = pd.read_csv(out / "results.csv")
    tests = pd.read_csv(out / "tests.csv")
    n_cohort = len(stems)  # 59: the zero-row slide is excluded
    assert len(res) == 2 * len(HEADS) * (1 + len(K_VALUES) * (1 + RANDOM_REPS))
    assert len(tests) == 2 * len(HEADS) * len(K_VALUES) and tests.p_holm.notna().all()
    # thin-slide exclusion: K=40 drops S000/S001/S002, K=20 drops S001/S002, K=10 drops S002
    k40 = res[(res["arm"] == "top40") & (res["head"] == "ridge")].iloc[0]
    k20 = res[(res["arm"] == "top20") & (res["head"] == "ridge")].iloc[0]
    k10 = res[(res["arm"] == "top10") & (res["head"] == "ridge")].iloc[0]
    assert k40.n_cohort == n_cohort - 3 and k20.n_cohort == n_cohort - 2
    assert k10.n_cohort == n_cohort - 1
    assert res[res.arm == "parent"].n_cohort.eq(n_cohort).all()
    # rank AUROC must equal the pairwise reference even under heavy ties
    for _ in range(20):
        s = rng.integers(0, 4, size=50).astype(float)
        lab = rng.integers(0, 2, size=50)
        assert abs(auc(s, lab) - auc_pairwise(s, lab)) < 1e-12
    # the gate must fire when the reference diverges (tight tol: the run-wide
    # GATE_TOLERANCE is patched to 1.0 above so the synthetic gate passes)
    try:
        check_gate(0.5, 0.9, 0.005)
        raise AssertionError("gate did not fire")
    except SystemExit:
        pass
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["verdicts"]) == set(STACKS)
    print("[self-test] K-ladder CV pipeline OK")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="/mnt/projects/mammaprint/k_ladder_cv/results")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            raise SystemExit(self_test(Path(td)))
    run_pipeline(Path(args.out))


if __name__ == "__main__":
    main()