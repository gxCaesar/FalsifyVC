# FalsifyVC (ICLR 2027)

Official analysis repository for **FalsifyVC: Error-Controlled Reliability Testing of Virtual Cell Models across Comparator Authorities** (accepted at **ICLR 2027**).

**Authors:** Guanxing Chen*, Yuanyuan Fang, Yukun Gao, Haohuai He, Zhenchao Tang, Lei Wang, Yu-An Huang*, Zhi-An Huang*  
**Correspondence:** `guanxing.chen@cityu-dg.edu.cn`, `yuanhuang@nwpu.edu.cn`, `huang.za@cityu-dg.edu.cn`

---

This archive contains the manuscript’s reliability analysis, focused unit tests, the six retained run-level summaries, per-target outputs, and manuscript tables. It also includes the corrected paired intervals, the synthetic latent-oracle diagnostic, the matched ordinary-inference comparison, and all six rank-sensitivity settings. The earlier five-context study is reported in `earlier_study/FalsifyVC_earlier_study.pdf`, including the battery, proofs, results and controls that preceded the run-level campaign. Raw Perturb-seq matrices, trained weights and prediction profiles are not included. Aggregate and per-target scores cannot reproduce training or cell-level rescoring. The rank module contains the original scoring and aggregation functions. Its raw-data loader and execution entry point are omitted. No biological validation is implied.

Use Python 3.9 or newer and install the pinned analysis dependencies with `python3 -m pip install -r requirements.txt`. The pins describe the locally tested analysis environment, not the original model-training environments.

Run all fenced commands below from the archive root. These tests and replays use bundled inputs and the supplied synthetic diagnostic, not the original model training or cell-level rescoring. Experimental scripts retained for provenance also require upstream project components that are not bundled, including `bioagentvc.data`, `bioagentvc.baselines`, `authority_a2_selector` and `authority_mechanism_controls`, as well as their data and model-specific dependencies. The offline commands below do not require those missing components.

Run the focused tests:

```bash
PYTHONPATH=code python3 -m unittest discover -s tests
```

The main reliability table can be regenerated from the retained summaries with:

```bash
PYTHONPATH=code python3 code/scripts/summarize_iclr_reliability.py \
  --analysis-root results/confirmatory_analysis --out-dir reproduced
```

Reproduce the rank summaries from the retained per-target scores and frozen choices:

```bash
python3 code/scripts/replay_rank_summaries.py --out-dir reproduced_rank
```

The expected output covers six settings, each with two coverage arms, and matches the retained summaries.

Reproduce the matched inference comparison (216 pointwise and 216 adjusted decisions):

```bash
python3 code/scripts/matched_method_comparison.py --analysis-root results/confirmatory_analysis --reference results/reliability_v2.json --out reproduced_matched.json
```

Reproduce the synthetic diagnostic (not a learned biological positive control):

```bash
PYTHONPATH=code python3 code/scripts/positive_signal_control.py --config configs/controls.json --out reproduced_positive.json
```

At the strongest prescribed amplitude, the retained results show 80/256 supported synthetic studies with 30 runs and 0/256 with 10 runs. Results for all amplitudes are retained.

Reproduce the independent-screen (Adamson) table from the scored 30-run analysis. The script recomputes every count, binomial tail and verdict from the stored run excesses:

```bash
python3 code/scripts/adamson_external_table.py results/adamson/analysis.json --tex reproduced_adamson.tex
```

Reproduce the positive-control table (Norman, 30 runs) from the retained result. The script recomputes counts and tails. Running the experiment itself with `code/scripts/norman_runlevel_positive_control.py` requires the Norman data and the unbundled upstream data and baseline modules described above:

```bash
python3 code/scripts/norman_positive_table.py results/norman_positive/result.json --tex reproduced_norman.tex
```

Reproduce the stronger-selector table from its four scored results:

```bash
python3 code/scripts/strong_selector_table.py results/stronger_selector --tex reproduced_selector.tex
```

Reproduce the target-resampling intervals and the seed-pairing bounds for the joint counts. The script first reproduces every stored comparator and run score. It refuses to overwrite an existing output JSON, so rerun in a fresh scratch copy or remove only the previously generated output before repeating this command:

```bash
python3 code/scripts/target_level_control.py --results results --out-json reproduced_target_level.json --out-tex reproduced_target_level.tex
```

Reproduce the Adamson multi-split table (thirty fresh target splits, one GEARS run each). The script recomputes every count, tail and verdict from the stored per-split excesses:

```bash
python3 code/scripts/adamson_multisplit_table.py results/adamson_multisplit/analysis.json --tex reproduced_multisplit.tex
```

Reproduce the Replogle multi-split table (twelve fresh target splits per screen, GEARS on its reference preprocessing, one run each). The script recomputes every count, tail and verdict from the stored per-split excesses. The experiment was run with `code/scripts/replogle_multisplit.py`, which requires the Replogle data, the unbundled upstream project modules and the original model-training environment:

```bash
python3 code/scripts/replogle_multisplit_table.py results/replogle_multisplit/analysis.json --tex reproduced_replogle.tex
```

Count the registered runs against the linear gene-embedding baseline. Its per-target scores on the registered datasets are in `results/linear_frozen.json`, and `code/scripts/linear_gene_embedding.py` contains the baseline and its self-test. In the console output of this replay and `linear_runs_table.py`, `K=a/b` lists the covered-arm and control-filled-arm success counts, not successes divided by the run budget. The JSON and TeX tables carry the actual run counts:

```bash
python3 code/scripts/linear_frozen_control.py results/linear_frozen.json results/per_target_scores --out reproduced_linear.json --tex reproduced_linear.tex
python3 code/scripts/linear_gene_embedding.py
```

Results for the GEARS runs in both Adamson tests against the same baseline are in `results/adamson/linear_baseline.json`. This file was written by `code/scripts/linear_adamson_control.py`, which requires the Adamson datasets and predictions.

Apply the run-level rule to the thirty bootstrap runs of the linear baseline as the predictor under test (`code/scripts/linear_runs.py` produced them from the registered datasets):

```bash
python3 code/scripts/linear_runs_table.py results/linear_runs.json results --out reproduced_linear_runs.json --tex reproduced_linear_runs.tex
```

Apply the run-level rule to STATE with training-data gene features, ten runs per screen. The features are built from training cells by `code/scripts/state_gene_features.py`, and the runs were scored by `code/scripts/state_features_score.py`, both using the Replogle data. The following script recomputes every count and verdict from the stored run excesses:

```bash
python3 code/scripts/state_features_table.py results/state_features.json --tex reproduced_state_features.tex
```

Reproduce the analysis crossing information access with selection rule (training-selected member, best member in hindsight, envelope) from the retained per-target scores:

```bash
python3 code/scripts/authority_factorial.py results/per_target_scores --out reproduced_factorial.json --tex reproduced_factorial.tex
```

Recompute the run-level counts under disjoint control references from each run's stored macro scores in `results/control_reference_macro_scores.json`, the per-run component of that sensitivity analysis. Then render the appendix table from the recomputed counts, which match `results/control_reference_runlevel.json` row for row:

```bash
python3 code/scripts/control_reference_runlevel.py --result results/control_reference_macro_scores.json --out reproduced_ctrlref.json
python3 code/scripts/control_reference_runlevel.py --render reproduced_ctrlref.json --tex reproduced_ctrlref.tex
```

Reproduce the paired table and its 100,000-resample intervals:

```bash
python3 code/scripts/paired_comparator_control.py --analysis-root results/confirmatory_analysis --out-json reproduced_paired.json --out-tex reproduced_paired.tex
```


## Additional ICLR 2027 Camera-Ready Artifacts

- `preregistration/`: Timestamped pre-registration protocol and amendments (`PREREGISTRATION_v1*.md`) with OpenTimestamps (`.ots`) proofs (preserved byte-for-byte for cryptographic verification). See `preregistration/TIMESTAMP_STATUS.md` for the current split between Bitcoin-anchored (10/19) and pending (9/19) proofs.
- `rebuttal_followups/`: Reproducible scripts and scored summaries for the STATE 40,000-step budget check (Appendix P, Table P.2), decision sensitivity bounds (Appendix X), and post-hoc DeSCOPE / full scGPT evaluations (Appendix Y, Table Y.1).

Run the follow-up table generators and Appendix X sensitivity checks (tested offline):

```bash
python3 rebuttal_followups/state40k.py
python3 rebuttal_followups/further_models.py
python3 rebuttal_followups/sensitivity.py results/
```

## Citation

```bibtex
@inproceedings{chen2027falsifyvc,
  title     = {FalsifyVC: Error-Controlled Reliability Testing of Virtual Cell Models across Comparator Authorities},
  author    = {Chen, Guanxing and Fang, Yuanyuan and Gao, Yukun and He, Haohuai and Tang, Zhenchao and Wang, Lei and Huang, Yu-An and Huang, Zhi-An},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
