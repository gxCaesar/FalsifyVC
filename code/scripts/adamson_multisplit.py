#!/usr/bin/env python3
"""Adamson multi-split test: one GEARS run on each of thirty fresh target splits.

The registered Adamson test repeated thirty training seeds on one 66/16 target split, so its run
count conditions on that split. Here each run gets its own split, drawn by the same procedure as the
registered one (sorted targets, 16 = round(0.2 x 82) test targets, numpy default_rng(seed).choice)
with seeds 20260920..20260949, and its own training seed. A run's excess is measured against the
comparators fitted on that run's own training targets, so K counts runs that clear the margin on a
fresh split and fresh training randomness together.

Subcommands
  prepare  build every split from the registered prepared files. First rebuilds the registered
           split from its own seed and stops unless every array equals the frozen dataset.
  worker   train and predict one split on one GPU, validate the prediction, then delete that
           run's own GEARS cache, which is regenerable and takes 2.8 GB.
  run      schedule workers over GPU slots read from a JSON file on every pass.
  score    score every split's run, after first reproducing the stored excess of registered run
           seed 1001 on the registered split for every authority and coverage arm.
  selftest split-drawing and decision checks that need no data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics as st
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REGISTERED_SEED = 20260919
SPLIT_SEEDS = [REGISTERED_SEED + i for i in range(1, 31)]
TRAIN_SEED = {s: 3000 + i for i, s in enumerate(SPLIT_SEEDS, start=1)}
TEST_FRACTION = 0.2
ASSETS = ("gene2go_all.pkl", "essential_all_data_pert_genes.pkl", "go_essential_all.tar.gz")
DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
AUTHORITIES = ("strong_fixed", "A1", "A2", "nested_guarded", "A3")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def draw_split(targets: list[str], seed: int) -> dict:
    """The registered procedure (audit_adamson_metadata_v3._candidate_split) with a given seed."""
    targets = sorted(targets)
    count = round(len(targets) * TEST_FRACTION)
    rng = np.random.default_rng(seed)
    test = sorted(rng.choice(np.asarray(targets, dtype=object), size=count, replace=False).tolist())
    return dict(seed=seed, train_targets=sorted(set(targets) - set(test)), test_targets=test)


def verdict(k: int, r: int, rho: float = RHO, alpha: float = ALPHA) -> tuple[str, float, float]:
    pmf = [math.comb(r, j) * rho ** j * (1 - rho) ** (r - j) for j in range(r + 1)]
    up, lo = sum(pmf[k:]), sum(pmf[:k + 1])
    return ("supported" if up <= alpha else "refuted" if lo <= alpha else "inconclusive"), up, lo


# ------------------------------------------------------------------------------------ prepare
def _build(full, split: dict, out: Path, project: Path):
    import anndata as ad
    sys.path[:0] = [str(project / "code")]
    from bioagentvc.data import load_official_split_anndata_dataset
    target = full.obs["fvc_target"].astype(str).to_numpy()
    train_mask = (target == "ctrl") | np.isin(target, split["train_targets"])
    eval_mask = np.isin(target, split["test_targets"])
    out.mkdir(parents=True, exist_ok=False)
    paths = {}
    for name, mask, label in (("train", train_mask, "train"), ("eval", eval_mask, "test")):
        idx = np.flatnonzero(mask)
        idx = idx[np.argsort(full.obs["source_row"].to_numpy()[idx], kind="stable")]
        part = full[idx].copy()
        part.obs["fvc_split"] = label
        paths[name] = out / f"adamson_{name}.h5ad"
        part.write_h5ad(paths[name], compression="gzip")
    dataset = load_official_split_anndata_dataset(
        paths["train"], paths["eval"], perturbation_key="fvc_target", control_label="ctrl",
        eval_name="external", exclude_controls_from_eval=True, seed=split["seed"])
    if (sorted(set(dataset.perturbations_train.astype(str))) != split["train_targets"]
            or sorted(set(dataset.perturbations_test.astype(str))) != split["test_targets"]):
        raise ValueError(f"split {split['seed']}: dataset targets differ from the drawn split")
    return dataset, paths


def prepare(registered: Path, out_root: Path, project: Path) -> dict:
    import anndata as ad
    sys.path[:0] = [str(project / "code")]
    from bioagentvc.data import load_dataset, save_dataset
    if out_root.exists():
        raise FileExistsError(out_root)
    tr = ad.read_h5ad(registered / "adamson_train.h5ad")
    ev = ad.read_h5ad(registered / "adamson_eval.h5ad")
    full = ad.concat([tr, ev], join="outer", merge="same")
    full.var = tr.var.copy()
    targets = sorted(set(full.obs["fvc_target"].astype(str)) - {"ctrl"})
    report = json.loads((registered / "split_report.json").read_text())["candidate_split"]
    # Check 1: the procedure reproduces the registered split lists from the registered seed.
    reference_split = draw_split(targets, REGISTERED_SEED)
    if (len(targets) != 82 or reference_split["train_targets"] != report["train_targets"]
            or reference_split["test_targets"] != report["test_targets"]):
        raise ValueError("split procedure does not reproduce the registered split")
    # Check 2: rebuilding the registered split yields the frozen dataset array for array.
    out_root.mkdir(parents=True)
    reference_ds, _ = _build(full, reference_split, out_root / "registered_rebuilt", project)
    frozen = load_dataset(registered / "adamson_external_v3.npz")
    for name in ("control_train", "perturbed_train", "perturbations_train",
                 "control_test", "perturbed_test", "perturbations_test"):
        a, b = getattr(reference_ds, name), getattr(frozen, name)
        if a.shape != b.shape or not np.array_equal(a, b):
            raise ValueError(f"rebuilt registered split differs from the frozen dataset: {name}")
    if list(reference_ds.genes) != list(frozen.genes):
        raise ValueError("rebuilt registered split has a different gene order")
    splits, seen = [], {tuple(report["test_targets"])}
    for seed in SPLIT_SEEDS:
        split = draw_split(targets, seed)
        if tuple(split["test_targets"]) in seen:
            raise ValueError(f"split seed {seed} repeats an earlier split")
        seen.add(tuple(split["test_targets"]))
        ds, paths = _build(full, split, out_root / f"split_{seed}", project)
        ds.metadata.update(official_split=False, split_source="adamson_multisplit",
                           split_seed=seed, expression_transform="none")
        save_dataset(ds, out_root / f"split_{seed}" / "adamson_external_v3.npz")
        splits.append(dict(split, train_seed=TRAIN_SEED[seed], n_train_cells=int(len(ds.perturbed_train)),
                           n_test_cells=int(len(ds.perturbed_test))))
    result = dict(status="prepared", reference_check="registered split rebuilt array for array",
                  n_targets=len(targets), splits=splits, prepared_at=_now())
    _write(out_root / "splits.json", result)
    return result


# ------------------------------------------------------------------------------------- worker
def _validate_prediction(out: Path, test_targets: list[str]) -> dict:
    if any(out.rglob("metrics.json")):
        raise ValueError("a test metric file was written")
    with np.load(out / "prediction_profiles.npz", allow_pickle=False) as data:
        covered = data["covered_perturbations"].astype(str).tolist()
        uncovered = json.loads(str(data["uncovered_json"].item()))
        missing = {record["perturbation"] for record in uncovered}
        if (set(covered) & missing or set(covered) | missing != set(test_targets)
                or any("not in the perturbation graph" not in r["reason"] for r in uncovered)
                or data["profiles"].shape != (len(covered), 5060)
                or not np.all(np.isfinite(data["profiles"]))):
            raise ValueError("prediction coverage or values invalid")
    return dict(covered=sorted(covered), uncovered=sorted(missing))


def worker(split_seed: int, gpu: int, prepared: Path, run_root: Path, project: Path,
           python: Path, assets: Path) -> int:
    split = next(s for s in json.loads((prepared / "splits.json").read_text())["splits"]
                 if s["seed"] == split_seed)
    data = prepared / f"split_{split_seed}"
    out = run_root / "runs" / f"split_{split_seed}"
    cache = run_root / "gears_cache" / f"split_{split_seed}"
    status_file = run_root / "status" / f"split_{split_seed}.json"
    rec = dict(split_seed=split_seed, train_seed=split["train_seed"], gpu=gpu, started_at=_now())
    _write(status_file, dict(rec, status="running"))
    try:
        cache.mkdir(parents=True, exist_ok=False)
        for asset in ASSETS:
            shutil.copy2(assets / asset, cache / asset)
        common = [str(python), "-m", "bioagentvc.cli", "gears-baseline-run",
                  "--dataset-path", str(data / "adamson_external_v3.npz"),
                  "--train-h5ad", str(data / "adamson_train.h5ad"),
                  "--eval-h5ad", str(data / "adamson_eval.h5ad"),
                  "--gears-data-root", str(cache), "--dataset-name", f"adamson_ms_{split_seed}",
                  "--perturbation-key", "fvc_target", "--control-label", "ctrl", "--batch-key", "",
                  "--epochs", "20", "--batch-size", "32", "--test-batch-size", "128",
                  "--hidden-size", "64", "--val-frac", "0.1", "--max-train-cells", "80000",
                  "--max-eval-cells", "20000", "--max-genes", "5060", "--seed", str(split["train_seed"]),
                  "--device", "cuda", "--checkpoint-dir", str(out / "checkpoint"),
                  "--profile-only", "--skip-internal-test-evaluation"]
        env = dict(os.environ, PYTHONPATH=str(project / "code"), CUDA_VISIBLE_DEVICES=str(gpu),
                   CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
                   OPENBLAS_NUM_THREADS="8", WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        for phase, extra in (("train", ["--phase", "train", "--output-dir", str(out / "train_artifacts")]),
                             ("predict", ["--phase", "predict", "--reuse-processed", "--output-dir", str(out)])):
            log_path = run_root / "logs" / f"{phase}_{split_seed}.log"
            with log_path.open("x") as log:
                rc = subprocess.run(common + extra, cwd=project, env=env, stdout=log,
                                    stderr=subprocess.STDOUT).returncode
            rec[f"{phase}_rc"] = rc
            if rc:
                raise RuntimeError(f"{phase} exited {rc}")
            text = log_path.read_text(errors="replace")
            if phase == "train" and ("Start Testing..." in text or re.search(
                    r"\bloss\b[^\n]*?[:=]\s*(?:nan|[+-]?inf(?:inity)?)\b", text, re.I)):
                raise ValueError("test scoring during training or nonfinite loss")
        rec["validation"] = _validate_prediction(out, split["test_targets"])
        # Remove only this run's own regenerable cache.
        if cache.parent != run_root / "gears_cache" or not cache.name.startswith("split_"):
            raise ValueError("refusing to remove an unexpected cache path")
        shutil.rmtree(cache)
        rec.update(status="completed", cache_removed=True, finished_at=_now())
        _write(status_file, rec)
        return 0
    except BaseException as exc:
        rec.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=_now())
        _write(status_file, rec)
        return 1


# ------------------------------------------------------------------------------------ run
def run(prepared: Path, run_root: Path, project: Path, python: Path, assets: Path,
        slots_file: Path) -> int:
    for name in ("runs", "gears_cache", "logs", "status"):
        (run_root / name).mkdir(parents=True, exist_ok=True)
    splits = [s["seed"] for s in json.loads((prepared / "splits.json").read_text())["splits"]]
    running: dict[int, tuple[subprocess.Popen, int]] = {}
    queue = [s for s in splits if not (run_root / "status" / f"split_{s}.json").exists()]
    failures = 0
    while queue or running:
        for seed, (proc, gpu) in list(running.items()):
            if proc.poll() is not None:
                failures += proc.returncode != 0
                del running[seed]
        slots = {int(k): int(v) for k, v in json.loads(slots_file.read_text()).items()}
        for gpu, cap in slots.items():
            while queue and sum(1 for _, g in running.values() if g == gpu) < cap:
                seed = queue.pop(0)
                cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--split-seed", str(seed),
                       "--gpu", str(gpu), "--prepared", str(prepared), "--run-root", str(run_root),
                       "--project", str(project), "--python", str(python), "--assets", str(assets)]
                running[seed] = (subprocess.Popen(cmd, cwd=project), gpu)
                print(f"{_now()} launched split {seed} on GPU {gpu}", flush=True)
        time.sleep(20)
    print(f"{_now()} all workers finished, failures={failures}", flush=True)
    return 1 if failures else 0


# ------------------------------------------------------------------------------------- score
def _modules(project: Path):
    sys.path[:0] = [str(project / "code/scripts"), str(project / "code")]
    authority = importlib.import_module("confirmatory_authority")
    mechanism = importlib.import_module("authority_mechanism_controls")
    helper = importlib.import_module("authority_a2_selector")
    from bioagentvc.data import load_dataset
    from bioagentvc.metrics import evaluate_prediction_report
    return authority, mechanism, helper, load_dataset, evaluate_prediction_report


def score_one(dataset_path: Path, prediction: Path, identity: dict, project: Path) -> dict:
    """Excess of one run over every authority in both coverage arms, comparators fitted on the
    split's own training targets (the same calls as score_adamson_external_v2.score)."""
    authority, mechanism, helper, load_dataset, evaluate = _modules(project)
    ds = load_dataset(dataset_path)
    targets = sorted(set(ds.perturbations_test.astype(str)))
    selection = mechanism.select_controls(mechanism.TrainingData.from_dataset(ds), targets,
                                          helper=helper, identity=identity, cache_dir=None)
    selected = mechanism.score_selected_comparators(ds, selection, helper=helper)
    fam = selected["comparator_scores"]
    choices = selection["selections"]
    values, coverage = authority.model_scores(ds, prediction, evaluate)
    covered = sorted(set(targets) & set(coverage))

    def comparators(ts):
        return {"A1": st.mean(fam[authority.A1_FIXED][t] for t in ts),
                "A2": st.mean(fam[choices["original_a2"][t]][t] for t in ts),
                "strong_fixed": st.mean(fam[choices["strong_fixed"][t]][t] for t in ts),
                "nested_guarded": st.mean(fam[choices["nested_guarded"][t]][t] for t in ts),
                "A3": st.mean(max(fam[b][t] for b in authority.FAMILY_B) for t in ts)}

    arms = {}
    for arm, ts in (("primary", covered), ("robust", targets)):
        comp = comparators(ts)
        model = st.mean(values[t] for t in ts)
        arms[arm] = dict(n_targets=len(ts), model=model, comparators=comp,
                         excess={k: model - v for k, v in comp.items()})
    return dict(test_targets=targets, covered_targets=covered,
                training_selected_member=selection["fixed_comparator"],
                training_selected_procedure=selection["selected_arm"], arms=arms)


def score(prepared: Path, run_root: Path, project: Path, registered: Path, k_seed1001: Path,
          k_analysis: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    # Check: reproduce registered run 1001's stored excess on the registered split.
    stored = json.loads(k_analysis.read_text())
    reference = score_one(registered / "adamson_external_v3.npz", k_seed1001,
                       dict(data_id="GEARS_adamson_corrected_H",
                            variant="source_processed_X_symbol_order_v3"), project)
    for arm in ("primary", "robust"):
        for name in AUTHORITIES:
            want = stored["arms"][arm]["authorities"][name]["run_excess"]["1001"]
            got = reference["arms"][arm]["excess"][name]
            if abs(want - got) > 1e-9:
                raise ValueError(f"reference mismatch {arm}/{name}: {got} vs {want}")
    splits = json.loads((prepared / "splits.json").read_text())["splits"]
    per_split = []
    for s in splits:
        seed = s["seed"]
        res = score_one(prepared / f"split_{seed}" / "adamson_external_v3.npz",
                        run_root / "runs" / f"split_{seed}" / "prediction_profiles.npz",
                        dict(data_id=f"GEARS_adamson_multisplit_{seed}",
                             variant="source_processed_X_symbol_order_v3"), project)
        if res["test_targets"] != s["test_targets"]:
            raise ValueError(f"split {seed}: scored targets differ from the drawn split")
        per_split.append(dict(split_seed=seed, train_seed=s["train_seed"], **res))
        print(f"split {seed}: member={res['training_selected_member']} "
              f"excess={res['arms']['primary']['excess']['strong_fixed']:+.4f}", flush=True)
    decisions = {}
    for delta in (DELTA, 0.0346):
        for rho in (RHO, 0.5):
            key = f"delta={delta},rho={rho}"
            decisions[key] = {}
            for name in AUTHORITIES:
                block = {}
                for arm in ("primary", "robust"):
                    ex = [p["arms"][arm]["excess"][name] for p in per_split]
                    k = sum(v > delta for v in ex)
                    v, up, lo = verdict(k, len(ex), rho)
                    block[arm] = dict(K=k, R=len(ex), verdict=v, p_supported=up, p_refuted=lo,
                                      mean_excess=float(np.mean(ex)), min_excess=float(np.min(ex)),
                                      max_excess=float(np.max(ex)), sd_excess=float(np.std(ex, ddof=1)))
                a, b = block["primary"]["verdict"], block["robust"]["verdict"]
                block["final"] = a if a == b else "inconclusive"
                decisions[key][name] = block
    result = dict(schema_version=1, plan="Adamson multi-split test", primary_authority="strong_fixed",
                  delta=DELTA, rho=RHO, alpha=ALPHA, reference_check="registered run 1001 reproduced to 1e-9",
                  n_splits=len(per_split), decisions=decisions, per_split=per_split, scored_at=_now())
    _write(out, result)
    return result


# ---------------------------------------------------------------------------------- selftest
def selftest() -> None:
    targets = [f"G{i:02d}" for i in range(82)]
    a, b = draw_split(targets, 1), draw_split(targets, 1)
    assert a == b and len(a["test_targets"]) == 16 and len(a["train_targets"]) == 66
    assert set(a["test_targets"]).isdisjoint(a["train_targets"])
    assert draw_split(targets, 2) != a
    assert verdict(28, 30)[0] == "supported" and verdict(27, 30)[0] == "inconclusive"
    assert verdict(16, 30)[0] == "refuted" and verdict(17, 30)[0] == "inconclusive"
    assert len(set(SPLIT_SEEDS)) == 30 and REGISTERED_SEED not in SPLIT_SEEDS
    print("selftest passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "worker", "run", "score", "selftest"))
    ap.add_argument("--registered", type=Path)
    ap.add_argument("--prepared", type=Path)
    ap.add_argument("--run-root", type=Path)
    ap.add_argument("--project", type=Path)
    ap.add_argument("--python", type=Path)
    ap.add_argument("--assets", type=Path)
    ap.add_argument("--slots", type=Path)
    ap.add_argument("--split-seed", type=int)
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--k-seed1001", type=Path)
    ap.add_argument("--k-analysis", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return 0
    if a.command == "prepare":
        r = prepare(a.registered, a.prepared, a.project)
        print(json.dumps({k: r[k] for k in ("status", "reference_check", "n_targets")}), len(r["splits"]), "splits")
        return 0
    if a.command == "worker":
        return worker(a.split_seed, a.gpu, a.prepared, a.run_root, a.project, a.python, a.assets)
    if a.command == "run":
        return run(a.prepared, a.run_root, a.project, a.python, a.assets, a.slots)
    r = score(a.prepared, a.run_root, a.project, a.registered, a.k_seed1001, a.k_analysis, a.out)
    print(json.dumps(r["decisions"][f"delta={DELTA},rho={RHO}"]["strong_fixed"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
