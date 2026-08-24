# Checkpoint & initialization exposure manifest (Phase 0)

Classifies every initialized component and every reused checkpoint by pretraining
source and target-COCO exposure, and records SHA-256 checksums (recomputed
2026-07-23). Machine-readable checksum copy:
`docs/old_label_repair/_ocr_ckpt_checksums.json`. The detached pipeline
re-verifies these before reuse and fails loudly on mismatch.

--------------------------------------------------------------------------------
## 1. Initialized components (per A/B/C/D/J model)

| Component | Module / source | Pretraining datasets | COCO-80 det. supervision? | Future LoCo classes supervised at init? | Setting |
|---|---|---|---|---|---|
| Image backbone (yolo12s) | `UltralyticsYOLOBackbone` ← `data/weights/yolo12s.pt` | **COCO detection (Ultralytics)** | **Yes (COCO-80)** | Yes (all 80 seen in generic COCO det. pretrain) | COCO-pretrained continual adaptation |
| Text encoder (CLIP) | `HuggingCLIPLanguageBackbone` ← `data/weights/clip-vit-base-patch32` | CLIP web image-text (WIT) | No detection supervision | No | generic pretrained init (frozen) |
| Neck `YOLOWorldPAFPN` | random init (then stage-0 trained) | — | via stage-0 base training only | No | trained from scratch on stage-0 |
| Head `YOLOWorldHead` (cls/reg/DFL) | random init (then stage-0 trained) | — | via stage-0 base training only | No | trained from scratch on stage-0 |

`data/weights/yolo12s.pt`: sha256
`e915c2c4286e3f6f8610ef106fa3f94a7b8c19b30eccede5887e22c33ef75f58`, 19,006,455 B
(from `artifacts/checkpoint_checksums.json`).

### Initialization-setting classification (Section 4)
Because the yolo12s image backbone carries **Ultralytics COCO-80 detection
pretraining**, the entire A/B/C/D/J experiment is a
**COCO-pretrained continual-adaptation pilot**, NOT a leakage-free standard CIOD
main result. This exposure is **identical across A/B/C/D** (same seed-specific
stage-0 checkpoint bytes) and identical in policy for J, so it does **not**
invalidate the controlled causal comparison (B−A, C−A, D−B, and the interaction
I = D−B−C+A). It only limits *absolute* claims. No alternative no-COCO-detection
initialization is substituted or downloaded in this task (offline box; provenance
of any substitute would be unverifiable → not guessed).

--------------------------------------------------------------------------------
## 2. Reused OCR run checkpoints (SHA-256, recomputed 2026-07-23)

Root: `runs/object_crop_replay/master_20260721_034448/runs/`

### Seed-specific stage-0 base checkpoints
These are the **shared init for A/B/C/D** AND the **frozen teacher for C/D**
(one frozen teacher per seed). A/B/C/D for a given seed must load identical
stage-0 bytes.

| Seed | file | sha256 | bytes |
|---|---|---|---|
| 0 | `stage0_seed0/epoch_20.pth` | `56b3e166daea50c9af8c8a1074d0c7921e4d86da2dae2cf5c6d9e6215b41b433` | 753,260,381 |
| 1 | `stage0_seed1/epoch_20.pth` | `6b65878a8116488bbdf2e97e9d62d593756db2ae8c2890754053676ec160886a` | 753,243,677 |
| 2 | `stage0_seed2/epoch_20.pth` | `80f9c11e31a059b27afd552be680120487821d096e4d3f61d4c960020ba6a60b` | 753,257,565 |

### Condition A finals (no_replay, stage 1)
| Seed | file | sha256 | bytes |
|---|---|---|---|
| 0 | `no_replay_seed0_stage1/epoch_20.pth` | `585939d03998d945a78a6486822adea6a1c64073307bca6dc0f1dec80c75db4b` | 746,077,085 |
| 1 | `no_replay_seed1_stage1/epoch_20.pth` | `ecf36d8135f2c8743240b3b3d5fe9e3ddf3053eb7e65f254fdb1c28d7f4a2d37` | 746,071,837 |
| 2 | `no_replay_seed2_stage1/epoch_20.pth` | `4f902f092aafde29c661d3214fbf9242c891890eaae181637fea72af90eb015f` | 746,063,005 |

### Condition B finals (replay, stage 1)
| Seed | file | sha256 | bytes |
|---|---|---|---|
| 0 | `replay_seed0_stage1/epoch_20.pth` | `84e8b4bd0944916de48cc0531ac28d37f3fbea50183f3612aa88f6f5deffe327` | 746,069,149 |
| 1 | `replay_seed1_stage1/epoch_20.pth` | `98e12487b355dbc5a0eaba92c532eab4c86e6c11ae7466ce0b5623ebc2ba50fa` | 746,067,677 |
| 2 | `replay_seed2_stage1/epoch_20.pth` | `557fad66643086b752a135de593bf6d924e8e811fd4e1c24d5cefdd293b02289` | 746,068,573 |

Existing A/B finals are **reused as-is**; the audit found no evidence they are
invalid or incomparable, so A/B are NOT retrained (Section 5/15). The new pipeline
performs only new fixed-evaluation and diagnostics on them, writing into new
directories and never modifying the original run.

--------------------------------------------------------------------------------
## 3. Teacher provenance (Sections 2, 6)

For each seed, the frozen teacher for C/D is that seed's `stage0_seed{s}/epoch_20.pth`
(checksums above). The teacher is prompted with the **40 old classes only**
(`data/continual_protocols/loco_coco_40_40/coco_class_texts_stage0.json`,
verified = person…toothbrush). No new classes are ever in a teacher prompt. Each
pseudo-label cache manifest stores the teacher checkpoint sha256 + old-prompt
order (Phase 2).

--------------------------------------------------------------------------------
## 4. OCR replay memory (condition B/D reuse)

`replay_seed{0,1,2}_stage1/replay_memory/metadata.json` declares
`budget_mb=100`, payload = PNG bytes only. The pipeline validates
`payload_bytes ≤ 100·1024·1024` and per-crop sha256 before D reuses them; it never
rebuilds them.
