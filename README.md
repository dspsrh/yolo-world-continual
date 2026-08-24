# YOLO-World Research Testbed — Backbone Swap & Continual Learning

A self-contained research repository built around the [YOLO-World](https://github.com/AILab-CVC/YOLO-World)
open-vocabulary detector. It contains two connected lines of work:

1. **A controlled backbone-swap benchmark** — replace YOLO-World's YOLOv8 vision backbone with newer
   YOLO generations (v9/v10/v11/v12/v26) under an *identical* COCO recipe, to find the best modern
   backbone. **YOLOv12s wins** (mAP 0.470 vs 0.428 baseline).
2. **A progression of class-incremental continual-learning experiments** on the winning
   **YOLOv12s-backbone** model, studying catastrophic forgetting and how to fix it: object-crop replay →
   frozen-teacher label repair → multi-stage rolling-teacher durability + gradient diagnostics.

> **Quick facts:** Python 3.10.12 · PyTorch 2.1.0 (CUDA 12.1) · single NVIDIA A100 80GB · License GPL-3.0
>
> **Non-invasive by design.** Everything lives under `~/yolo_world_test`. Upstream repos
> (`third_party/mmyolo`, the cloned YOLO-World, and the read-only protocol reference `~/cv_proj/yolo_iod`)
> are **never modified** — code is made importable via `PYTHONPATH`, not by editing sources.

---

## Contents

- [Experiments at a glance](#experiments-at-a-glance)
- [The research arc](#the-research-arc)
- [Repository layout](#repository-layout)
- [Environments](#environments)
- [Data & weights](#data--weights)
- [1. Backbone-swap benchmark](#1-backbone-swap-benchmark)
- [2. Object-crop replay (40+40)](#2-object-crop-replay-4040)
- [3. Old-object label repair (2×2 factorial)](#3-old-object-label-repair-22-factorial)
- [4. Multi-stage rolling-teacher + gradient audit (40+20+20)](#4-multi-stage-rolling-teacher--gradient-audit-402020)
- [Command reference](#command-reference)
- [What's tracked in git](#whats-tracked-in-git)
- [Credits & upstream](#credits--upstream)
- [License](#license)

---

## Experiments at a glance

| # | Experiment | Question | Protocol | Headline result | Docs |
|---|---|---|---|---|---|
| 1 | **Backbone swap** | Which modern YOLO backbone is best for YOLO-World? | COCO, 6 backbones, identical recipe | **YOLOv12s** best mAP **0.470** (v8 baseline 0.428); v9s the only regression | [§1](#1-backbone-swap-benchmark) · [notebook](results/notebooks/backbone_swap_analysis.ipynb) |
| 2 | **Object-crop replay** | Does minimal object-crop replay reduce forgetting? | COCO **40+40**, conditions A/B, seeds 0–2 | Replay cuts forgetting **−0.055**; AP_old 0.000 → **0.055** | [docs](docs/object_crop_replay/README.md) · [notebook](results/object_crop_replay/Object_Crop_Replay_results_summary.ipynb) |
| 3 | **Old-object label repair** | Does frozen-teacher label repair beat replay, and are they complementary? | COCO **40+40**, **2×2 factorial** A/B/C/D + joint J | Repair AP_old **0.437** (≈ joint 0.483) ≫ replay 0.057; repair & replay are **substitutive** | [docs](docs/old_label_repair/README.md) · [notebook](results/old_label_repair/Old_Label_Repair_results_summary.ipynb) |
| 4 | **Multi-stage gradient audit** | Is label repair durable over 3 stages? What causes the residual gap? | LoCo COCO **40+20+20**; rolling teacher + oracle + Gradient Audit v2 | Diagnostic (non-interventional); attributes the residual gap by source & scale | [docs](docs/multistage_gradient_audit/README.md) · [notebook](results/multistage_gradient_audit/Multistage_Gradient_Audit_results_summary.ipynb) |

All continual experiments (2–4) use **YOLOv12s-backbone YOLO-World** and share the COCO incremental
protocol machinery recovered from the read-only reference repo `~/cv_proj/yolo_iod`.

## The research arc

```
Backbone swap  ──▶  pick winner (YOLOv12s)  ──▶  continual learning on that backbone
                                                   │
   2. object-crop replay  ─▶  replay curbs forgetting a little, but old objects still barely recover
   3. label repair (2×2)  ─▶  frozen-teacher label repair recovers old objects ~to the joint bound;
                               replay adds nothing on top (substitutive, not complementary)
   4. gradient audit      ─▶  does repair stay durable across 3 stages, and *why* does a gap remain?
                               (rolling teacher + oracle residual-gap + non-interventional gradient audit)
```

---

## Repository layout

```
yolo_world_test/
├── adapters/            # UltralyticsYOLOBackbone: taps P3/P4/P5 into MMYOLO's registry (no source edits)
├── configs/             # backbone-swap configs (auto-generated) …
│   └── continual/       #   … + continual protocols/, conditions, diagnostics
├── src/                 # experiment libraries (pure logic + transforms, unit-tested)
│   ├── object_crop_replay/        multistage_gradient_audit/  old_label_repair/
├── scripts/             # env.sh, download_data.sh, gen_configs.py, train.py, benchmark.py,
│   │                    #   collect_results.py, promote.py, run_pipeline.sh
│   ├── object_crop_replay/        # setup_venv.sh, master_pipeline.sh, launch/status/stop/resume
│   ├── old_label_repair/          # per-experiment detached master pipelines
│   └── multistage_gradient_audit/
├── tools/               # CLI runners: continual/, old_label_repair/, multistage_gradient_audit/, backbone_swap/
├── tests/               # 00_env_check, 01_build_forward, 02_pipeline_smoke + per-experiment unit tests
├── yw_src/              # patched copy of the `yolo_world` package (2 import/loss bug-fixes; see below)
├── third_party/mmyolo/  # vendored MMYOLO 0.6.0 (base configs + registry) — NOT the YOLO-World repo
├── docs/                # per-experiment protocol/implementation/results docs
├── results/             # aggregated tables, CSVs, comparison reports, analysis notebooks, figures, PDFs
│
│   # ---- gitignored (heavy / machine-specific; regenerate or fetch — see below) ----
├── data/                # COCO + weights + continual protocols (~42 GB)
├── runs/                # continual-experiment master runs, checkpoints, logs (~62 GB)
├── work_dirs/           # backbone-swap training outputs + logs (~13 GB)
├── artifacts/           # generated previews, checksums, manifests
├── logs/                # pipeline stdout/stderr
├── venv/                # backbone-swap environment
└── .venv-object-crop-replay/   # continual-experiments environment
```

**Write-boundary rule (inherited by every experiment):** all intentional writes stay inside
`~/yolo_world_test`; the external protocol reference `~/cv_proj/yolo_iod` and the cloned YOLO-World are
read-only. Every continual script sources `scripts/object_crop_replay/project_env.sh` + `path_guard.sh`.

---

## Environments

Two isolated virtualenvs (both gitignored; PyTorch ships its own CUDA 12.1 runtime, so the system CUDA
toolkit is never used).

| venv | Used by | Activate |
|---|---|---|
| `venv/` | Backbone-swap benchmark (§1) | `source scripts/env.sh && source venv/bin/activate` |
| `.venv-object-crop-replay/` | Continual experiments (§2–4) | `bash scripts/object_crop_replay/setup_venv.sh` (once), then `source scripts/object_crop_replay/project_env.sh && source .venv-object-crop-replay/bin/activate` |

Core stack (identical across both, pinned): **PyTorch 2.1.0+cu121**, **mmcv 2.1.0** (local wheel),
**mmengine 0.10.6**, **mmdet 3.3.0**, **mmyolo 0.6.0** (vendored, via `PYTHONPATH`), **ultralytics 8.4.60**
(v8–v26 architectures + weights), **transformers 4.36.2** (CLIP ViT-B/32 text encoder), albumentations 1.3.1.
The continual lock file adds Jupyter tooling for the result notebooks.

- Lock files: [`requirements-object-crop-replay.txt`](requirements-object-crop-replay.txt) /
  [`.lock.txt`](requirements-object-crop-replay.lock.txt) and
  [`requirements-multistage-gradient-audit.lock.txt`](requirements-multistage-gradient-audit.lock.txt).
- `mmyolo` and `yolo_world` are imported via `PYTHONPATH` (see `scripts/env.sh`), never `pip install -e`,
  so no source tree is built or modified.

**Two fixes to the cloned YOLO-World fork** (kept as a shadowing copy in `yw_src/`, originals untouched):
`detectors/yolo_world.py` — a `SyntaxError` (`…, None = …` → `…, _ = …`); and
`dense_heads/yolo_world_head.py` — `loss()` now forwards `txt_masks` to `loss_by_feat`.

---

## Data & weights

Data lives under `data/` (**gitignored, ~42 GB**) and is fetched or regenerated — never committed:

| Data | Role | Location |
|---|---|---|
| COCO 2017 (train/val/annotations) | Train / val / benchmark; source for incremental splits | `data/coco/` |
| CLIP ViT-B/32 | Frozen text encoder (offline) | `data/weights/clip-vit-base-patch32/` |
| Ultralytics `.pt` (v8/9/10/11/12/26 s) | COCO-pretrained backbone init | `data/weights/*.pt` |
| Continual protocols | Deterministic COCO 40+40 / 40+20+20 splits + fixed-eval sets | `data/continual_protocols/` |

This machine has **no DNS**, so downloads use AliDNS (223.5.5.5) + `curl --resolve`:

```bash
bash scripts/download_data.sh all      # mmcv wheel, CLIP (hf-mirror.com), COCO (HTTP) — run with full network
```

Continual splits are generated (not downloaded) from COCO by `tools/continual/create_incremental_split.py`.

---

## 1. Backbone-swap benchmark

**Goal:** measure what happens when YOLO-World's YOLOv8 backbone is replaced by YOLOv9/10/11/12/26, with
everything else held identical, so the backbone is the only variable.

### How the swap works (no source edits)

YOLO-World's `MultiModalYOLOBackbone` builds its image backbone from the **MMYOLO registry** and feeds
P3/P4/P5 feature maps (strides 8/16/32) into the text-fusion neck `YOLOWorldPAFPN`. The v9–v26 models are
**Ultralytics**, not MMYOLO — so `adapters/ultralytics_backbone.py` adds an adapter backbone that:

1. instantiates the chosen Ultralytics architecture from its COCO-pretrained `.pt` (or `.yaml`),
2. keeps only the backbone and taps P3/P4/P5 (auto-detected by stride via a dummy forward — architecture-agnostic), and
3. registers itself into the MMYOLO registry as `UltralyticsYOLOBackbone`.

Configs then set `model.backbone.image_model.type = 'UltralyticsYOLOBackbone'` and pull the adapter in via
`custom_imports` — **zero edits to YOLO-World or MMYOLO.** Neck/head widths are probed live from each backbone
by `scripts/gen_configs.py`, so configs always match reality:

| backbone | P3 | P4 | P5 | vision params | GFLOPs @640 |
|---|---|---|---|---|---|
| yolov8s (baseline) | 128 | 256 | 512 | 12.76 M | 16.4 |
| yolov9s | 128 | 192 | 256 | 7.09 M | 13.3 |
| yolov10s | 128 | 256 | 512 | 11.57 M | 16.0 |
| yolo11s | 256 | 256 | 512 | 17.04 M | 28.6 |
| yolo12s | 256 | 256 | 512 | 17.05 M | 30.0 |
| yolo26s | 256 | 256 | 512 | 17.04 M | 28.6 |

The text-fusion neck capacity and the contrastive head are held **identical** across variants; only
`in/out_channels` track the backbone. Backbone ← Ultralytics COCO-pretrained; neck/head ← random; text
encoder ← frozen CLIP ViT-B/32. This is a controlled *backbone ablation*, not a re-run of full YOLO-World
pretraining.

### Screen → promote training funnel

Training all six to 80 epochs is ~6 GPU-days, so `scripts/run_pipeline.sh` uses a funnel: the **baseline
`yolov8s` runs the full 80 epochs**; every other backbone is **screened to 40e** (an exact prefix of the 80e
schedule — only `train_cfg.max_epochs` is capped, the LR/mosaic schedule is unchanged, so `mAP@40` is
directly comparable); variants within a small margin of the baseline are **promoted** (resumed 40 → 80) by
`scripts/promote.py`. Losers are dropped.

### Results (COCO val2017 bbox mAP) — final

`mAP@40` is the controlled screening number; `best mAP` is the best epoch of the full 80e run; deltas are vs
the `yolov8s` baseline. Regenerated by `scripts/collect_results.py` → [`results/map_results.md`](results/map_results.md).

| backbone | mAP@40 | best mAP | best ep | AP50 | AP75 | params vis (M) | GFLOPs | FPS fp16 | vs v8 best |
|---|---|---|---|---|---|---|---|---|---|
| **yolo12s** | 0.462 | **0.470** | 71 | 0.643 | 0.509 | 17.05 | 30.0 | 64.6 | **+0.042** |
| **yolo26s** | 0.455 | **0.469** | 77 | 0.639 | 0.512 | 17.04 | 28.6 | 83.8 | **+0.041** |
| yolo11s | 0.452 | 0.458 | 69 | 0.628 | 0.497 | 17.04 | 28.6 | 85.0 | +0.030 |
| yolov10s | 0.444 | 0.448 | 65 | 0.619 | 0.488 | 11.57 | 16.0 | 84.8 | +0.020 |
| yolov8s (baseline) | 0.421 | 0.428 | 69 | 0.591 | 0.464 | 12.76 | 16.4 | 95.6 | baseline |
| yolov9s | 0.415 | 0.415 | 40 | 0.580 | 0.452 | 7.09 | 13.3 | 58.8 | −0.013 (dropped @40e) |

**Key findings** (full reasoning + 9 figures in the [analysis notebook](results/notebooks/backbone_swap_analysis.ipynb)):

- **Every newer backbone except `yolov9s` beats the v8 baseline**, and the 40e ranking matches the 80e
  ranking → the screen→promote funnel is sound.
- **Gains come mostly from small objects** — the wider 256-ch P3 in 11s/12s/26s lifts AP-small from 0.237 (v8) to ~0.28–0.29.
- **`yolov10s` is a Pareto win** (+0.020 mAP with *fewer* params and FLOPs than v8).
- **`yolov9s` is the only regression** (narrow P4/P5 + memory-bound GELAN → least accurate *and* slowest).
- **FLOPs ≠ speed**, and **close-mosaic (last 10e) helped only `yolo26s`** (+0.007), neutral-to-harmful elsewhere.

For reference, official YOLO-World-S (Objects365+GoldG pretrain, then COCO) reaches ~45.7 mAP; our baseline
42.8 comes from a COCO-only, neck/head-from-scratch controlled ablation — the point is the **relative**
comparison, not absolute SOTA.

### Run it

```bash
source scripts/env.sh && source venv/bin/activate

python scripts/gen_configs.py                       # probe channels, regenerate 6 configs
python tests/01_build_forward.py                    # build + forward + loss for all 6 variants
python scripts/benchmark.py --all                   # size/speed → results/benchmark_speed.{md,json}

# full workflow (baseline 80e already done): screen the other 5 @40e, auto-promote winners 40→80
nohup setsid bash scripts/run_pipeline.sh > logs/pipeline_stdouterr.log 2>&1 &

python scripts/collect_results.py                   # aggregate mAP → results/map_results.{md,json}
```

---

## 2. Object-crop replay (40+40)

**Question:** does minimal, class-balanced ABR-inspired **object-crop replay** reduce catastrophic
forgetting in the YOLOv12s-backbone YOLO-World under COCO 40+40 (2 stages)? The *only* difference between
conditions is replay — no KD/pseudo-labels/teacher.

| condition | AP_all | AP_old | AP_new | forgetting |
|---|---|---|---|---|
| A — no replay | 0.2139 | 0.0003 | 0.4274 | 0.4816 |
| B — replay | 0.2402 | 0.0552 | 0.4251 | 0.4267 |

**Effect of replay:** AP_old **+0.0549**, forgetting **−0.0549**, AP_all +0.0263, AP_new −0.0023 (negligible).
Replay helps, but old-class recovery is still very low — motivating experiment 3.

```bash
bash scripts/object_crop_replay/setup_venv.sh
bash scripts/object_crop_replay/launch_detached.sh
bash scripts/object_crop_replay/status.sh <master-run-dir>
```

Details: [docs/object_crop_replay/](docs/object_crop_replay/README.md) ·
results: [comparison.md](results/object_crop_replay/comparison.md) ·
[notebook](results/object_crop_replay/Object_Crop_Replay_results_summary.ipynb).

---

## 3. Old-object label repair (2×2 factorial)

**Question:** does **frozen-teacher old-object label repair** recover old objects that crop replay misses,
and are label repair and replay *complementary*? Same 40+40 protocol, publication-controlled fixed
evaluation, seeds 0/1/2, interaction `I = D − B − C + A`.

| ID | crop replay | label repair | AP_old | AP_new | AP_all | F_fixed |
|---|---|---|---|---|---|---|
| A | no | no | 0.0003 | 0.4305 | 0.2139 | 0.4815 |
| B | yes | no | 0.0573 | 0.4276 | 0.2402 | 0.4246 |
| **C** | no | **yes** | **0.4366** | 0.4241 | 0.4280 | **0.0452** |
| D | yes | yes | 0.4260 | 0.4236 | 0.4227 | 0.0558 |
| J | joint upper bound | — | 0.4829 | 0.4152 | 0.4477 | −0.0010 |

**Findings:** label repair (**C**) recovers old objects **~8×** better than replay (AP_old 0.437 vs 0.057),
nearly reaching the joint upper bound (0.483) and cutting forgetting from 0.48 → 0.05. **D ≈ C** (interaction
≈ 0) → replay and repair are **substitutive, not complementary**: once labels are repaired, replay adds
nothing.

```bash
bash scripts/old_label_repair/launch_detached.sh
```

Details: [docs/old_label_repair/](docs/old_label_repair/README.md) ·
results: [comparison.md](results/old_label_repair/comparison.md) ·
[notebook](results/old_label_repair/Old_Label_Repair_results_summary.ipynb).

---

## 4. Multi-stage rolling-teacher + gradient audit (40+20+20)

**Questions** (LoCo COCO 40+20+20, cumulative 40 → 60 → 80):

1. **Recursive durability** — does frozen-teacher label repair stay near joint training when the final
   teacher was itself trained on repaired labels?
2. **Residual gap** — is the remaining gap to joint caused by teacher-missed old objects, or by
   optimization/representation interference?
3. **Gradient** — do source-/scale-resolved gradient measurements predict old-class degradation?

This experiment is **diagnostic and non-interventional**: it implements rolling label repair, oracle
residual-gap attribution (O-IGNORE / O-POSITIVE probes, watermarked as diagnostic — not a valid IOD method),
and **Gradient Audit v2** (functional-AdamW virtual update, harmful-energy metrics). It does *not* add
gradient correction, PEFT, or KD — it determines which mechanism to build next.

Run `master_20260822_011238` (seeds 0/1/2): 7/9 valid-method runs aggregated; oracle rows are excluded from
valid-method means. Numbers and attributions are in the notebook and CSVs.

```bash
bash scripts/multistage_gradient_audit/launch_detached.sh
# fast CPU-only sanity: MSA_SMOKE=1 bash scripts/multistage_gradient_audit/launch_detached.sh
```

Details: [docs/multistage_gradient_audit/](docs/multistage_gradient_audit/README.md) ·
results: [comparison.md](results/multistage_gradient_audit/comparison.md) ·
[notebook](results/multistage_gradient_audit/Multistage_Gradient_Audit_results_summary.ipynb).

> **Interpretation caveat (all continual experiments).** Absolute numbers carry a COCO-pretrained
> continual-adaptation exposure caveat (init = Ultralytics COCO-80 detection pretrain); the *within-experiment*
> A/B/C/D comparisons are controlled (identical exposure).

---

## Command reference

| Task | Command |
|---|---|
| Backbone-swap env | `source scripts/env.sh && source venv/bin/activate` |
| Continual env | `source scripts/object_crop_replay/project_env.sh && source .venv-object-crop-replay/bin/activate` |
| Download data | `bash scripts/download_data.sh all` (full network) |
| Backbone: single train | `python scripts/train.py configs/yoloworld_s_yolo12s_coco.py --amp --work-dir work_dirs/yolo12s` |
| Backbone: full funnel | `nohup setsid bash scripts/run_pipeline.sh > logs/pipeline_stdouterr.log 2>&1 &` |
| Backbone: collect results | `python scripts/collect_results.py` |
| Object-crop replay | `bash scripts/object_crop_replay/launch_detached.sh` |
| Old label repair | `bash scripts/old_label_repair/launch_detached.sh` |
| Multi-stage gradient audit | `bash scripts/multistage_gradient_audit/launch_detached.sh` |
| Env / build / pipeline smoke tests | `python tests/00_env_check.py && python tests/01_build_forward.py && python tests/02_pipeline_smoke.py` |

---

## What's tracked in git

**Tracked:** source (`adapters/`, `src/`, `tools/`, `scripts/`, `tests/`), configs, docs, and small
result summaries (`results/` — CSVs, comparison reports, notebooks, figures, PDFs).

**Not tracked** (heavy / machine-specific — regenerate or fetch): `data/` (~42 GB), `runs/` (~62 GB),
`work_dirs/` (~13 GB), the two virtualenvs, `artifacts/`, `logs/`, caches, and model-weight blobs
(`*.pt`, `*.pth`, `*.onnx`, `*.ckpt`, `*.safetensors`, …). See [`.gitignore`](.gitignore). Datasets are
fetched via `scripts/download_data.sh`; experiment runs are reproduced by re-launching the pipelines above.

---

## Credits & upstream

A controlled benchmark **built on existing open-source projects** — not a from-scratch model. Full credit to:

| project | role here | where | license |
|---|---|---|---|
| **YOLO-World** (AILab-CVC) | the open-vocabulary detector being studied | patched copy of the `yolo_world` package in [`yw_src/`](yw_src/) (2 bug-fixes) | GPL-3.0 |
| **MMYOLO** (OpenMMLab) | base configs + model registry for the backbone adapter | vendored in [`third_party/mmyolo/`](third_party/mmyolo/) (original `LICENSE` intact) | GPL-3.0 |
| **Ultralytics** | v8/9/10/11/12/26 architectures + COCO-pretrained backbone weights | runtime dependency (pip; not redistributed) | AGPL-3.0 |
| **OpenMMLab** mmcv / mmengine / mmdet | training + `CocoMetric` eval stack | runtime dependency (pip) | Apache-2.0 |
| **HuggingFace Transformers** | CLIP ViT-B/32 text encoder | runtime dependency | Apache-2.0 |
| **COCO 2017** | train / val data | not redistributed (fetch via `scripts/`) | CC-BY 4.0 / Flickr terms |

Continual-learning protocols were recovered from the read-only reference repo `~/cv_proj/yolo_iod`.

Original work in this repo: the `UltralyticsYOLOBackbone` adapter ([`adapters/`](adapters/)), the
auto-generated configs and continual configs ([`configs/`](configs/)), the pipeline/benchmark/experiment
code ([`scripts/`](scripts/), [`tools/`](tools/), [`src/`](src/)), the tests ([`tests/`](tests/)), and the
analysis in [`results/`](results/) and [`docs/`](docs/).

## License

Released under the **GNU General Public License v3.0** ([`LICENSE`](LICENSE)), because it builds on and
redistributes GPL-3.0 code (YOLO-World and MMYOLO). Vendored upstream code keeps its own license
(`third_party/mmyolo/LICENSE`). The **Ultralytics** architectures/weights this benchmark initialises from
are **AGPL-3.0** — if you build on those weights, review Ultralytics' terms.
