#!/usr/bin/env python3
"""Replogle multi-split test: GEARS on its reference preprocessing, one run on each
of twelve fresh target splits of each Replogle screen.

Each split is drawn by the registered Replogle procedure (targets with at
least 20 cells, sorted, numpy default_rng(seed).shuffle, the first round(0.2 n) held out) with its
own seed. Expression is normalised to 10,000 counts per cell and log1p-transformed, the GEARS
reference preprocessing, instead of the raw counts of the confirmatory campaign. The training file
is subsampled once by the GEARS wrapper's own rule (at most 80,000 cells, a fifth controls) with
the run's training seed, and both GEARS and the comparators are fitted on exactly those cells.

Subcommands
  prepare  check the procedure (seed 7 reproduces the registered test targets), then build the
           splits of one screen in parallel, writing a ready marker per split.
  worker   train and predict one split on one GPU, validate the prediction, delete that run's own
           GEARS cache.
  run      schedule workers over GPU slots, launching a split once its ready marker exists.
  score    reproduce registered GEARS run 1 on the registered split for A1, A2 and A3, then score
           every completed split against every authority and the linear gene-embedding baseline.
  selftest checks that need no data.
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
SCREENS = {
    "K562": dict(source="ReplogleWeissman2022_K562_essential.h5ad", frozen="replogle_K562_full.npz",
                 seeds=[20260950 + i for i in range(1, 13)], train_base=5000),
    "RPE1": dict(source="ReplogleWeissman2022_rpe1.h5ad", frozen="replogle_RPE1_full.npz",
                 seeds=[20260970 + i for i in range(1, 13)], train_base=6000),
}
REGISTERED_SEED, TEST_FRAC, MIN_CELLS = 7, 0.2, 20
MAX_TRAIN, MAX_EVAL, TARGET_SUM = 80000, 20000, 1e4
ASSETS = ("gene2go_all.pkl", "essential_all_data_pert_genes.pkl", "go_essential_all.tar.gz")
DELTA, RHO, ALPHA = 0.0139, 0.75, 0.0125
AUTHORITIES = ("strong_fixed", "A1", "A2", "nested_guarded", "A3", "linear")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def train_seed(screen: str, split_seed: int) -> int:
    return SCREENS[screen]["train_base"] + SCREENS[screen]["seeds"].index(split_seed) + 1


def eligible_targets(labels: np.ndarray) -> list[str]:
    values, counts = np.unique(labels[labels != "control"], return_counts=True)
    return sorted(values[counts >= MIN_CELLS].tolist())


def draw_split(eligible: list[str], seed: int) -> dict:
    """make_replogle_split.py, line for line."""
    rng = np.random.default_rng(seed)
    order = np.array(sorted(eligible), dtype=object)
    rng.shuffle(order)
    n_test = max(1, int(round(TEST_FRAC * len(order))))
    return dict(seed=seed, test_targets=sorted(order[:n_test].tolist()),
                train_targets=sorted(order[n_test:].tolist()))


def verdict(k: int, r: int, rho: float = RHO, alpha: float = ALPHA) -> tuple[str, float, float]:
    pmf = [math.comb(r, j) * rho ** j * (1 - rho) ** (r - j) for j in range(r + 1)]
    up, lo = sum(pmf[k:]), sum(pmf[:k + 1])
    return ("supported" if up <= alpha else "refuted" if lo <= alpha else "inconclusive"), up, lo


def lognorm(x: np.ndarray) -> np.ndarray:
    total = x.sum(axis=1, keepdims=True, dtype=np.float64)
    if np.any(total <= 0):
        raise ValueError("a cell has zero counts")
    return np.log1p(x * (TARGET_SUM / total)).astype(np.float32)


# ------------------------------------------------------------------------------------ prepare
_SOURCE = {}


def _build_one(args) -> dict:
    screen, seed, out_root, project = args
    import anndata as ad
    import scipy.sparse as sp
    sys.path[:0] = [str(project / "code")]
    from bioagentvc.data import load_official_split_anndata_dataset, save_dataset
    from bioagentvc.official_gears import _select_train_rows
    src = _SOURCE["adata"]
    labels = _SOURCE["labels"]
    split = draw_split(_SOURCE["eligible"], seed)
    tseed = train_seed(screen, seed)
    out = out_root / f"split_{seed}"
    out.mkdir(parents=True, exist_ok=False)
    is_ctrl = labels == "control"
    train_rows = np.flatnonzero(is_ctrl | np.isin(labels, split["train_targets"]))
    eval_rows = np.flatnonzero(is_ctrl | np.isin(labels, split["test_targets"]))
    chosen = _select_train_rows(obs_values=labels[train_rows], control_label="control",
                                max_cells=MAX_TRAIN, seed=tseed)
    train_rows = train_rows[chosen]
    paths = {}
    for name, rows in (("train", train_rows), ("eval", eval_rows)):
        part = ad.AnnData(X=sp.csr_matrix(lognorm(np.asarray(src.X[rows]))),
                          obs=src.obs.iloc[rows][["perturbation", "batch"]].copy(),
                          var=src.var.copy())
        part.obs["split"] = name
        paths[name] = out / f"{name}.h5ad"
        part.write_h5ad(paths[name], compression="gzip")
    ds = load_official_split_anndata_dataset(
        paths["train"], paths["eval"], perturbation_key="perturbation", control_label="control",
        eval_name="test", batch_key="batch", max_train_cells=None, max_eval_cells=MAX_EVAL,
        seed=REGISTERED_SEED)
    got_test = sorted(set(ds.perturbations_test.astype(str)))
    got_train = set(ds.perturbations_train.astype(str))
    if got_test != split["test_targets"] or not got_train <= set(split["train_targets"]):
        raise ValueError(f"{screen} split {seed}: dataset targets differ from the drawn split")
    if len(ds.perturbed_train) != int((~is_ctrl[train_rows]).sum()):
        raise ValueError(f"{screen} split {seed}: comparators would not see every GEARS training cell")
    ds.metadata.update(official_split=False, split_source="replogle_multisplit",
                       split_seed=seed, train_seed=tseed, expression_transform="normalize_total_1e4_log1p")
    save_dataset(ds, out / "dataset.npz")
    record = dict(split, screen=screen, train_seed=tseed, n_train_cells=int(len(train_rows)),
                  n_train_perturbed=int(len(ds.perturbed_train)), n_train_targets=len(got_train),
                  n_eval_cells=int(len(eval_rows)), n_test_truth_cells=int(len(ds.perturbed_test)),
                  ready_at=_now())
    _write(out / "READY.json", record)
    return record


def prepare(screen: str, data_dir: Path, frozen_dir: Path, out_root: Path, project: Path,
            workers: int, only: list[int] | None = None) -> dict:
    import anndata as ad
    import multiprocessing as mp
    if out_root.exists():
        raise FileExistsError(out_root)
    cfg = SCREENS[screen]
    adata = ad.read_h5ad(data_dir / cfg["source"])
    labels = adata.obs["perturbation"].astype(str).to_numpy()
    eligible = eligible_targets(labels)
    # Check: the registered seed reproduces the registered held-out targets exactly.
    with np.load(frozen_dir / cfg["frozen"], allow_pickle=False) as frozen:
        frozen_test = sorted(set(frozen["perturbations_test"].astype(str)))
        frozen_train = set(frozen["perturbations_train"].astype(str))
        frozen_genes = [str(g) for g in frozen["genes"]]
    reference = draw_split(eligible, REGISTERED_SEED)
    if reference["test_targets"] != frozen_test or not frozen_train <= set(reference["train_targets"]):
        raise ValueError(f"{screen}: the procedure does not reproduce the registered split")
    if list(adata.var_names.astype(str)) != frozen_genes:
        raise ValueError(f"{screen}: the gene panel differs from the registered dataset")
    sample = np.asarray(adata.X[:2000])
    if not np.array_equal(sample, np.round(sample)) or sample.min() < 0:
        raise ValueError(f"{screen}: the source is not raw counts")
    seen = {tuple(reference["test_targets"])}
    for seed in cfg["seeds"]:
        test = tuple(draw_split(eligible, seed)["test_targets"])
        if test in seen:
            raise ValueError(f"{screen}: split seed {seed} repeats an earlier split")
        seen.add(test)
    out_root.mkdir(parents=True)
    _write(out_root / "reference_split.json", dict(screen=screen, n_eligible=len(eligible),
                                          n_test=len(reference["test_targets"]),
                                          reference_check="seed 7 reproduces the registered test targets",
                                          checked_at=_now()))
    _SOURCE.update(adata=adata, labels=labels, eligible=eligible)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        seeds = [s for s in cfg["seeds"] if not only or s in only]
        records = pool.map(_build_one, [(screen, s, out_root, project) for s in seeds], chunksize=1)
    result = dict(status="prepared", screen=screen, n_eligible=len(eligible), splits=records,
                  prepared_at=_now())
    _write(out_root / "splits.json", result)
    return result


# ------------------------------------------------------------------------------------- worker
def _validate_prediction(out: Path, test_targets: list[str], n_genes: int) -> dict:
    if any(out.rglob("metrics.json")):
        raise ValueError("a test metric file was written")
    with np.load(out / "prediction_profiles.npz", allow_pickle=False) as data:
        covered = data["covered_perturbations"].astype(str).tolist()
        uncovered = json.loads(str(data["uncovered_json"].item()))
        missing = {record["perturbation"] for record in uncovered}
        if (set(covered) & missing or set(covered) | missing != set(test_targets)
                or data["profiles"].shape != (len(covered), n_genes)
                or not np.all(np.isfinite(data["profiles"]))):
            raise ValueError("prediction coverage or values invalid")
    reasons = sorted({r.get("reason", "") for r in uncovered})
    return dict(covered=len(covered), uncovered=sorted(missing), reasons=reasons)


def worker(screen: str, split_seed: int, gpu: int, prepared: Path, run_root: Path, project: Path,
           python: Path, assets: Path, cache_root: Path | None = None) -> int:
    split = json.loads((prepared / screen / f"split_{split_seed}" / "READY.json").read_text())
    data = prepared / screen / f"split_{split_seed}"
    tag = f"{screen}_{split_seed}"
    out = run_root / "runs" / tag
    cache_root = cache_root or run_root / "gears_cache"
    cache = cache_root / tag
    status_file = run_root / "status" / f"{tag}.json"
    rec = dict(screen=screen, split_seed=split_seed, train_seed=split["train_seed"], gpu=gpu,
               started_at=_now())
    _write(status_file, dict(rec, status="running"))
    try:
        with np.load(data / "dataset.npz", allow_pickle=False) as d:
            n_genes = len(d["genes"])
        cache.mkdir(parents=True, exist_ok=False)
        for asset in ASSETS:
            shutil.copy2(assets / asset, cache / asset)
        common = [str(python), "-m", "bioagentvc.cli", "gears-baseline-run",
                  "--dataset-path", str(data / "dataset.npz"),
                  "--train-h5ad", str(data / "train.h5ad"), "--eval-h5ad", str(data / "eval.h5ad"),
                  "--gears-data-root", str(cache), "--dataset-name", f"replogle_ms_{tag}",
                  "--perturbation-key", "perturbation", "--control-label", "control",
                  "--batch-key", "batch", "--epochs", "20", "--batch-size", "32",
                  "--test-batch-size", "128", "--hidden-size", "64", "--val-frac", "0.1",
                  "--max-train-cells", str(MAX_TRAIN), "--max-eval-cells", str(MAX_EVAL),
                  "--seed", str(split["train_seed"]), "--device", "cuda",
                  "--checkpoint-dir", str(out / "checkpoint"), "--profile-only",
                  "--skip-internal-test-evaluation"]
        env = dict(os.environ, PYTHONPATH=str(project / "code"), CUDA_VISIBLE_DEVICES=str(gpu),
                   CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6",
                   OPENBLAS_NUM_THREADS="6", WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        for phase, extra in (("train", ["--phase", "train", "--output-dir", str(out / "train_artifacts")]),
                             ("predict", ["--phase", "predict", "--reuse-processed", "--output-dir", str(out)])):
            log_path = run_root / "logs" / f"{phase}_{tag}.log"
            with log_path.open("x") as log:
                rc = subprocess.run(common + extra, cwd=project, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
            rec[f"{phase}_rc"] = rc
            if rc:
                raise RuntimeError(f"{phase} exited {rc}")
            text = log_path.read_text(errors="replace")
            if phase == "train" and ("Start Testing..." in text or re.search(
                    r"\bloss\b[^\n]*?[:=]\s*(?:nan|[+-]?inf(?:inity)?)\b", text, re.I)):
                raise ValueError("test scoring during training or nonfinite loss")
        rec["validation"] = _validate_prediction(out, split["test_targets"], n_genes)
        # Remove only this run's own regenerable cache.
        if cache.parent != cache_root or cache.name != tag:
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
        slots_file: Path, only: set[str] | None = None, exclude: set[str] | None = None,
        cache_root: Path | None = None) -> int:
    for name in ("runs", "gears_cache", "logs", "status"):
        (run_root / name).mkdir(parents=True, exist_ok=True)
    # Alternate the screens so that both advance at the same rate.
    queue = [(scr, s) for pair in zip(SCREENS["K562"]["seeds"], SCREENS["RPE1"]["seeds"])
             for scr, s in zip(("K562", "RPE1"), pair)]
    queue = [q for q in queue if not (run_root / "status" / f"{q[0]}_{q[1]}.json").exists()
             and (not only or f"{q[0]}_{q[1]}" in only) and f"{q[0]}_{q[1]}" not in (exclude or set())]
    running: dict[tuple, tuple[subprocess.Popen, int]] = {}
    failures = 0
    while queue or running:
        for key, (proc, gpu) in list(running.items()):
            if proc.poll() is not None:
                failures += proc.returncode != 0
                del running[key]
        slots = {int(k): int(v) for k, v in json.loads(slots_file.read_text()).items()}
        # Runs started by an earlier scheduler still hold their GPU until their status file changes.
        mine = {f"{k[0]}_{k[1]}" for k in running}
        held = []
        for rec in (run_root / "status").glob("*.json"):
            try:
                r = json.loads(rec.read_text())
            except ValueError:
                continue
            if r.get("status") == "running" and rec.stem not in mine:
                held.append(int(r["gpu"]))
        for gpu, cap in slots.items():
            while sum(1 for _, g in running.values() if g == gpu) + held.count(gpu) < cap:
                ready = [q for q in queue
                         if (prepared / q[0] / f"split_{q[1]}" / "READY.json").exists()]
                if not ready:
                    break
                scr, seed = ready[0]
                queue.remove(ready[0])
                cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--screen", scr,
                       "--split-seed", str(seed), "--gpu", str(gpu), "--prepared", str(prepared),
                       "--run-root", str(run_root), "--project", str(project),
                       "--python", str(python), "--assets", str(assets)]
                if cache_root:
                    cmd += ["--cache-root", str(cache_root)]
                running[(scr, seed)] = (subprocess.Popen(cmd, cwd=project, stdin=subprocess.DEVNULL), gpu)
                print(f"{_now()} launched {scr} split {seed} on GPU {gpu}", flush=True)
        time.sleep(20)
    print(f"{_now()} all workers finished, failures={failures}", flush=True)
    return 1 if failures else 0


# ------------------------------------------------------------------------------------- score
def _modules(project: Path):
    sys.path[:0] = [str(project / "code/scripts"), str(project / "code")]
    authority = importlib.import_module("confirmatory_authority")
    mechanism = importlib.import_module("authority_mechanism_controls")
    helper = importlib.import_module("authority_a2_selector")
    linear = importlib.import_module("linear_gene_embedding")
    from bioagentvc.data import load_dataset
    from bioagentvc.metrics import evaluate_prediction_report
    return authority, mechanism, helper, linear, load_dataset, evaluate_prediction_report


def linear_scores(ds, linear, authority, evaluate) -> tuple[dict, list]:
    targets = sorted(set(ds.perturbations_test.astype(str)))
    profiles, covered = linear.fit_predict(ds.genes, ds.perturbed_train, ds.perturbations_train,
                                           ds.control_train.mean(axis=0), targets)
    labels = ds.perturbations_test.astype(str)
    pred = np.empty_like(ds.perturbed_test, dtype=np.float32)
    for t in targets:
        pred[labels == t] = profiles[t].reshape(1, -1)
    rep = evaluate(ds.control_test, ds.perturbed_test, pred, ds.perturbations_test)
    return authority._per_pert(rep), covered


def score_one(dataset_path: Path, prediction: Path, identity: dict, project: Path) -> dict:
    authority, mechanism, helper, linear, load_dataset, evaluate = _modules(project)
    ds = load_dataset(dataset_path)
    targets = sorted(set(ds.perturbations_test.astype(str)))
    selection = mechanism.select_controls(mechanism.TrainingData.from_dataset(ds), targets,
                                          helper=helper, identity=identity, cache_dir=None)
    selected = mechanism.score_selected_comparators(ds, selection, helper=helper)
    fam = selected["comparator_scores"]
    choices = selection["selections"]
    lin, lin_covered = linear_scores(ds, linear, authority, evaluate)
    values, coverage = authority.model_scores(ds, prediction, evaluate)
    covered = sorted(set(targets) & set(coverage))

    def comparators(ts):
        return {"A1": st.mean(fam[authority.A1_FIXED][t] for t in ts),
                "A2": st.mean(fam[choices["original_a2"][t]][t] for t in ts),
                "strong_fixed": st.mean(fam[choices["strong_fixed"][t]][t] for t in ts),
                "nested_guarded": st.mean(fam[choices["nested_guarded"][t]][t] for t in ts),
                "A3": st.mean(max(fam[b][t] for b in authority.FAMILY_B) for t in ts),
                "linear": st.mean(lin[t] for t in ts)}

    arms = {}
    for arm, ts in (("primary", covered), ("robust", targets)):
        comp = comparators(ts)
        model = st.mean(values[t] for t in ts)
        arms[arm] = dict(n_targets=len(ts), model=model, comparators=comp,
                         excess={k: model - v for k, v in comp.items()})
    return dict(test_targets=targets, covered_targets=covered,
                linear_covered=len(lin_covered), training_selected_member=selection["fixed_comparator"],
                training_selected_procedure=selection["selected_arm"], arms=arms)


def _score_task(args):
    return score_one(*args)


def split_task(prepared: Path, run_root: Path, project: Path, screen: str, seed: int) -> tuple:
    return (prepared / screen / f"split_{seed}" / "dataset.npz",
            run_root / "runs" / f"{screen}_{seed}" / "prediction_profiles.npz",
            dict(data_id=f"replogle_{screen}_multisplit_{seed}", variant="lognorm"), project)


def _cached(run_root: Path, key: tuple):
    kind, screen, seed = key
    path = run_root / "scored" / f"{screen}_{seed}.json"
    return json.loads(path.read_text()) if kind == "split" and path.exists() else None


def score_watch(prepared: Path, run_root: Path, project: Path, workers: int) -> int:
    """Score each split as soon as its run has completed, caching the result; the scoring is the
    same call `score` makes, which then reads the cache instead of recomputing."""
    import multiprocessing as mp
    (run_root / "scored").mkdir(parents=True, exist_ok=True)
    pending = {(scr, s) for scr in SCREENS for s in SCREENS[scr]["seeds"]}
    with mp.get_context("spawn").Pool(workers) as pool:
        running = {}
        while pending or running:
            for key in list(pending):
                scr, seed = key
                rec = run_root / "status" / f"{scr}_{seed}.json"
                if not rec.exists():
                    continue
                status = json.loads(rec.read_text()).get("status")
                if status == "failed":
                    pending.discard(key)
                elif status == "completed" and len(running) < workers:
                    running[key] = pool.apply_async(_score_task, (split_task(prepared, run_root, project, scr, seed),))
                    pending.discard(key)
            for key, job in list(running.items()):
                if job.ready():
                    try:
                        _write(run_root / "scored" / f"{key[0]}_{key[1]}.json", job.get())
                        print(f"{_now()} scored {key[0]} split {key[1]}", flush=True)
                    except Exception as exc:  # left for `score` to recompute
                        print(f"{_now()} scoring failed {key[0]} split {key[1]}: {exc!r}", flush=True)
                    del running[key]
            finished = (run_root / "run.rc").exists() or (run_root.parent / "run.rc").exists()
            if finished and not running and not any(
                    (run_root / "status" / f"{k[0]}_{k[1]}.json").exists() for k in pending):
                break
            time.sleep(30)
    return 0


def score(prepared: Path, run_root: Path, project: Path, frozen_dir: Path, reference_runs: Path,
          reference_json: Path, out: Path, workers: int) -> dict:
    import multiprocessing as mp
    if out.exists():
        raise FileExistsError(out)
    tasks, keys = [], []
    for screen in SCREENS:
        # Check: registered GEARS run 1 on the registered split, A1/A2/A3, both arms.
        tasks.append((frozen_dir / SCREENS[screen]["frozen"],
                      reference_runs / screen / "GEARS" / "seed1" / "prediction_profiles.npz",
                      dict(data_id=f"replogle_{screen}_frozen_v1", variant="full"), project))
        keys.append(("reference", screen, None))
        for seed in SCREENS[screen]["seeds"]:
            rec = run_root / "status" / f"{screen}_{seed}.json"
            if rec.exists() and json.loads(rec.read_text()).get("status") == "completed":
                tasks.append(split_task(prepared, run_root, project, screen, seed))
                keys.append(("split", screen, seed))
    cached = [_cached(run_root, key) for key in keys]
    todo = [i for i, c in enumerate(cached) if c is None]
    with mp.get_context("spawn").Pool(workers) as pool:
        fresh = pool.map(_score_task, [tasks[i] for i in todo], chunksize=1)
    results = list(cached)
    for i, res in zip(todo, fresh):
        results[i] = res
    per_split = {s: [] for s in SCREENS}
    reference_checks = {}
    for (kind, screen, seed), res in zip(keys, results):
        if kind == "reference":
            stored = json.loads((reference_json / f"confirm_R10_GEARS_{screen}_full.json").read_text())
            for arm in ("primary", "robust"):
                for name in ("A1", "A2", "A3"):
                    want = stored["arms"][arm][name]["W"]["1"]
                    got = res["arms"][arm]["excess"][name]
                    if abs(want - got) > 1e-6:
                        raise ValueError(f"reference mismatch {screen} {arm}/{name}: {got} vs {want}")
            reference_checks[screen] = "registered GEARS run 1 reproduced to 1e-6 for A1, A2 and A3"
            continue
        split = json.loads((prepared / screen / f"split_{seed}" / "READY.json").read_text())
        if res["test_targets"] != split["test_targets"]:
            raise ValueError(f"{screen} split {seed}: scored targets differ from the drawn split")
        per_split[screen].append(dict(split_seed=seed, train_seed=split["train_seed"], **res))
    decisions = {}
    for screen in SCREENS:
        runs = per_split[screen]
        for delta in (DELTA, 0.0346):
            for rho in (RHO, 0.5):
                key = f"{screen}|delta={delta},rho={rho}"
                decisions[key] = {}
                for name in AUTHORITIES:
                    block = {}
                    for arm in ("primary", "robust"):
                        ex = [p["arms"][arm]["excess"][name] for p in runs]
                        if not ex:
                            continue
                        k = sum(v > delta for v in ex)
                        v, up, lo = verdict(k, len(ex), rho)
                        block[arm] = dict(K=k, R=len(ex), verdict=v, p_supported=up, p_refuted=lo,
                                          mean_excess=float(np.mean(ex)), min_excess=float(np.min(ex)),
                                          max_excess=float(np.max(ex)),
                                          sd_excess=float(np.std(ex, ddof=1)) if len(ex) > 1 else None)
                    if block:
                        a, b = block["primary"]["verdict"], block["robust"]["verdict"]
                        block["final"] = a if a == b else "inconclusive"
                    decisions[key][name] = block
    result = dict(schema_version=1, plan="Replogle multi-split test, GEARS reference preprocessing",
                  primary_authority="strong_fixed", delta=DELTA, rho=RHO, alpha=ALPHA, reference_checks=reference_checks,
                  n_runs={s: len(per_split[s]) for s in SCREENS}, decisions=decisions,
                  per_split=per_split, scored_at=_now())
    _write(out, result)
    return result


def linear_frozen(frozen_dir: Path, project: Path, out: Path) -> dict:
    """Post hoc on the registered datasets: per-target scores of the linear baseline."""
    authority, _, _, linear, load_dataset, evaluate = _modules(project)
    result = {}
    for screen in SCREENS:
        for space in ("full", "log"):
            ds = load_dataset(frozen_dir / f"replogle_{screen}_{space}.npz")
            scores, covered = linear_scores(ds, linear, authority, evaluate)
            result[f"{screen}_{space}"] = dict(per_target=scores, covered=covered,
                                               n_targets=len(scores))
            print(screen, space, "mean", round(float(np.mean(list(scores.values()))), 6),
                  "covered", len(covered), "of", len(scores), flush=True)
    _write(out, dict(schema_version=1, baseline="linear gene embedding, pca_dim 10, ridge 0.1",
                     results=result, computed_at=_now()))
    return result


# ---------------------------------------------------------------------------------- selftest
def selftest() -> None:
    elig = [f"G{i:04d}" for i in range(2021)]
    a = draw_split(elig, 7)
    assert len(a["test_targets"]) == 404 and len(a["train_targets"]) == 1617
    assert set(a["test_targets"]).isdisjoint(a["train_targets"]) and draw_split(elig, 7) == a
    labels = np.array(["control"] * 5 + ["A"] * 20 + ["B"] * 19)
    assert eligible_targets(labels) == ["A"]
    x = np.array([[1.0, 3.0], [2.0, 2.0]], dtype=np.float32)
    assert np.allclose(lognorm(x), np.log1p(x / x.sum(1, keepdims=True) * 1e4))
    assert verdict(4, 12)[0] == "refuted" and verdict(5, 12)[0] == "inconclusive"
    assert verdict(12, 12)[0] == "inconclusive"
    seeds = SCREENS["K562"]["seeds"] + SCREENS["RPE1"]["seeds"]
    assert len(set(seeds)) == 24 and REGISTERED_SEED not in seeds
    assert train_seed("K562", SCREENS["K562"]["seeds"][0]) == 5001
    print("selftest passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "worker", "run", "score", "score-watch", "linear-frozen",
                                        "selftest"))
    ap.add_argument("--screen", choices=tuple(SCREENS))
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--frozen-dir", type=Path)
    ap.add_argument("--prepared", type=Path)
    ap.add_argument("--run-root", type=Path)
    ap.add_argument("--project", type=Path)
    ap.add_argument("--python", type=Path)
    ap.add_argument("--assets", type=Path)
    ap.add_argument("--slots", type=Path)
    ap.add_argument("--split-seed", type=int)
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--reference-runs", type=Path)
    ap.add_argument("--reference-json", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", help="comma-separated SCREEN_SEED tags (run) or seeds (prepare)")
    ap.add_argument("--exclude", help="comma-separated SCREEN_SEED tags the scheduler must skip")
    ap.add_argument("--cache-root", type=Path, help="directory for GEARS caches (default run_root/gears_cache)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.command == "selftest":
        selftest()
        return 0
    if a.command == "prepare":
        r = prepare(a.screen, a.data_dir, a.frozen_dir, a.prepared / a.screen, a.project, a.workers,
                    [int(x) for x in a.only.split(",")] if a.only else None)
        print(json.dumps({k: r[k] for k in ("status", "screen", "n_eligible")}), len(r["splits"]), "splits")
        return 0
    if a.command == "worker":
        return worker(a.screen, a.split_seed, a.gpu, a.prepared, a.run_root, a.project, a.python, a.assets,
                      a.cache_root)
    if a.command == "run":
        return run(a.prepared, a.run_root, a.project, a.python, a.assets, a.slots,
                   set(a.only.split(",")) if a.only else None,
                   set(a.exclude.split(",")) if a.exclude else None, a.cache_root)
    if a.command == "score-watch":
        return score_watch(a.prepared, a.run_root, a.project, a.workers)
    if a.command == "linear-frozen":
        linear_frozen(a.frozen_dir, a.project, a.out)
        return 0
    r = score(a.prepared, a.run_root, a.project, a.frozen_dir, a.reference_runs, a.reference_json, a.out,
              a.workers)
    for screen in SCREENS:
        print(screen, json.dumps(r["decisions"][f"{screen}|delta={DELTA},rho={RHO}"]["strong_fixed"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
