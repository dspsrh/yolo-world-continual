# Results — rolling-teacher durability + oracle residual-gap + Gradient Audit v2

Completed detached run `runs/multistage_gradient_audit/master_20260822_011238`
(`overall_status=completed`, `exit_code=0`, `home_boundary_valid=true`,
`yolo_iod_unchanged=true`, ~36 h wall, seeds 0,1,2). All numbers below are recomputed
from machine-readable outputs by `src/multistage_gradient_audit/report_lib.py`.

Deliverables:
- Notebook (executed, all detail + inline figures/tables):
  `results/multistage_gradient_audit/Multistage_Gradient_Audit_results_summary.ipynb`
- PDF report: `results/multistage_gradient_audit/Multistage_Gradient_Audit_report.pdf`
- Figures: `results/multistage_gradient_audit/figures/01..08_*.png`
- CSVs: `results/multistage_gradient_audit/{main_summary,main_summary_by_seed,
  gradient_audit_v2_summary,oracle_residual_attribution}.csv`

## Main valid-method table (final, all-80 prompt; mean±std over seeds; MS-J seed 0)

| Condition | AP_T0 | AP_T1 | AP_T2 | AP_all | AP_old | Avg forget | BWT | Joint gap (AP_all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MS-A | 0.000±0.000 | 0.002±0.000 | 0.376±0.001 | 0.094±0.000 | 0.001±0.000 | 0.375 | -0.375 | 0.360 |
| MS-C | 0.403±0.001 | 0.418±0.000 | 0.369±0.001 | 0.398±0.000 | 0.408±0.001 | 0.061 | -0.061 | 0.056 |
| MS-J | 0.490 | 0.461 | 0.377 | 0.454 | 0.480 | N/A | N/A | 0 (ref) |

## Findings by question

**Q1 — recursive durability: YES.** MS-C recovers old-class AP from 0.0006 (MS-A,
catastrophic forgetting) to **0.408**, ~85% of the joint bound (0.480), across BOTH
transitions with a teacher trained on repaired labels. Oldest task T0 (age 2) retained
at 0.403 vs 0.000 (MS-A) / 0.490 (MS-J). No disproportionate T0-vs-T1 collapse.

**Q2 — residual gap only partly from teacher coverage.** Seed-0 MS-C→MS-J old-AP gap =
0.073. `O-IGNORE` closes +0.003 (4.5%); `O-POSITIVE` closes +0.025 (35%). ~60% of the
gap survives full oracle recovery of teacher-missed old objects ⇒ optimization/
representation interference is a live candidate; contradictory-background suppression is
not the lever. (Oracle rows are watermarked and excluded from method means.)

**Q3 — no strong causal gradient-interference signal.** Every optimizer-aware virtual
update (real checkpoint AdamW moments) predicts a **negative** old-loss change; harmful
energy is small across P3/P4/P5. Loss decomposition reconstructs the exact head loss
(<1e-6); non-mutation proven. ⇒ do not recommend generic whole-model gradient projection.

**Mechanism — recursive teacher aging.** Held-out pseudo recall drops 0.52 (T0→T1) →
0.43 (T1→T2), precision held ~0.90 by calibration; small old objects are the weakest
subgroup (AP_T0,small ≈ 0.21 MS-C vs 0.26 MS-J).

## Recommended next mechanism
Targeted **scale- and class-age-conditioned recall/calibration** improvement to the
rolling label repair (esp. small + age-2 objects), evaluated against this MS-C baseline
and the O-POSITIVE oracle ceiling. A conflict-triggered gradient correction is **not**
justified by the current evidence.

## Limitations
- MS-J is seed-0 only in this run; joint comparisons use seed-0 MS-J vs 3-seed MS-C means.
- Oracle diagnostics are seed-0 final-transition only (mechanism attribution).
- Gradient probes are on final per-stage checkpoints (saved optimizer state); MS-A probes
  synthesize the pseudo source from the MS-C cache (counterfactual).
- COCO-80-detection-pretrained init ⇒ controlled continual adaptation, not leakage-free CIOD.

## Regenerate
```
python -c "from src.multistage_gradient_audit.report_lib import *; \
  R=load_results('runs/multistage_gradient_audit/master_20260822_011238'); \
  make_figures(R,'results/multistage_gradient_audit/figures')"
python -m nbconvert --to notebook --execute --inplace \
  results/multistage_gradient_audit/Multistage_Gradient_Audit_results_summary.ipynb
python tools/multistage_gradient_audit/make_report_pdf.py \
  --master-run-dir runs/multistage_gradient_audit/master_20260822_011238
```
(Report tooling `nbconvert`/`ipykernel` was installed into `.venv-object-crop-replay`;
recorded in `requirements-multistage-gradient-audit.lock.txt`. Core torch/CUDA unchanged.)
