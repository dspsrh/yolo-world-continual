# Results — old-object label repair × object-crop replay

Master run `runs/old_label_repair/master_20260723_220743/` completed all 11 phases
(2026-07-25); `YOLO_IOD_ROOT` verified unchanged; all writes under `$HOME`.

Deliverables:
- **Notebook:** `results/old_label_repair/Old_Label_Repair_results_summary.ipynb`
- **PDF report:** `results/old_label_repair/Old_Label_Repair_report.pdf`
- **CSVs:** `summary.csv`, `summary_by_seed.csv`, `factorial_interactions.csv`,
  `efficiency_and_storage.csv`; **figures:** `results/old_label_repair/figures/`

## Headline (fixed evaluation, cumulative 80-class prompt, mean±std over seeds 0/1/2)

| Condition | AP_old | AP_new | AP_all | F_fixed ↓ | AP_old_S | AP_old_M | AP_old_L |
|---|---|---|---|---|---|---|---|
| A no-replay      | 0.0003±0.0002 | 0.4305±0.0004 | 0.2139±0.0002 | 0.4815±0.0013 | 0.0000 | 0.0000 | 0.0006 |
| B replay         | 0.0573±0.0007 | 0.4276±0.0003 | 0.2402±0.0004 | 0.4246±0.0020 | 0.0117 | 0.0391 | 0.1591 |
| C label-repair   | **0.4366±0.0012** | 0.4241±0.0021 | **0.4280±0.0010** | **0.0452±0.0020** | 0.2787 | 0.5051 | 0.5949 |
| D replay+repair  | 0.4260±0.0025 | 0.4236±0.0013 | 0.4227±0.0015 | 0.0558±0.0036 | 0.2525 | 0.4889 | 0.5955 |
| J joint UB       | 0.4829±0.0005 | 0.4152±0.0009 | 0.4477±0.0004 | −0.0010±0.0010 | 0.3300 | 0.5471 | 0.6508 |

## Key findings
1. **Frozen-teacher label repair (C) nearly eliminates catastrophic forgetting**:
   AP_old 0.0003 (A) → 0.4366 (C), ~90% of the joint bound J (0.4829); forgetting
   0.4815 → 0.0452.
2. **Object-crop replay alone (B) helps only modestly** (0.0573).
3. **Substitutive, not complementary**: D ≈ C (0.4260); factorial interaction
   `I = D−B−C+A = −0.0676` for AP_old (negative). Once label repair is active,
   replay adds nothing.
4. **New-class learning preserved** (AP_new ~0.42–0.43); AP_all 0.2139 → 0.4280 (C).
5. **Pseudo-label quality**: ~58% of the ~74,110 hidden old objects recovered as
   pseudo-positives, +~22% ignore-covered, ~17% teacher-miss; held-out precision
   ≈ 0.90; leakage audit passed (all seeds).
6. **Gradient diagnostics**: source-decomposed loss reconstructs the total (<1e-6);
   conflicts are a minority (C ~28–41/152, D ~29–34/152), concentrated in specific
   neck scales; new-GT vs pseudo-old gradients largely aligned.
7. **Cost**: label repair adds no optimizer steps; ~2.1 h/run, ~1 GB peak GPU.

## Advancement gates (all met)
D−B: +0.369 AP_old (≫0.020), +0.183 AP_all (≫0.010); −0.004 AP_new (≤0.005);
+0.241 AP_old_small (≫0.010); held-out precision ≈0.90 (≥0.85); interaction
negative/interpretable. **Next**: memory-light label repair + selective adaptation;
conflict-triggered branch/scale correction (not implemented here).

## Caveat
COCO-pretrained backbone init → continual-adaptation pilot, not leakage-free CIOD;
identical across A/B/C/D/J so the comparison is controlled, absolute claims limited.

Regenerate: see the notebook's §10 or
`tools/old_label_repair/{aggregate_results,make_report_assets,make_report_pdf}.py`.
