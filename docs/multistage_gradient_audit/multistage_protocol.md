# Canonical LoCo COCO 40+20+20 protocol (Phase 1 / Section 5)

Recovered, generated, verified, and **frozen**. This is the scientific gate for the
whole experiment; it passed without needing to invent any split.

--------------------------------------------------------------------------------
## 1. Authoritative source (read-only `yolo_iod`)

- File: `cv_proj/yolo_iod/YOLO-IOD/script/loco_coco_split.py`
  (sha256 `675fabc0d0afd4d8…`; full value in `protocol_manifest.yaml`).
- yolo_iod git: repo `YOLO-IOD`, branch `master`,
  HEAD `7fc06dd06f3d719fe05e517e7fcfdb6c19719a20`.
- The `__main__` dispatch maps `pattern == "40+20+20"` -> group list **`g_40_20`**,
  which has THREE task groups (40, 20, 20). This is the authoritative naming.
- Assignment policy (verbatim): `random.seed(42)` at import; each image containing
  ≥1 grouped object is assigned to exactly one stage via `random.choice(groups)` in
  source image order → mutually-exclusive stage train images; other-stage
  annotations on an assigned image are dropped; VAL is cumulative.

Only the PROTOCOL is taken. None of yolo_iod's CL mechanisms (KD/CPR/IKS/GPS/
unknown/pseudo) are used or imported.

`yolo_iod` currently has only `data/coco/loco_annotations/40+40(order)/` on disk — it
does **not** contain a pre-generated 40+20+20 split — so the split is reproduced into
`PROJECT_ROOT` (never written beside the source dataset).

--------------------------------------------------------------------------------
## 2. Task groups (recovered, verified against `g_40_20`)

- **T0 (40, contiguous ids 0–39)**: person, bicycle, car, motorcycle, airplane, bus,
  train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench,
  bird, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella,
  handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat,
  baseball glove, skateboard, surfboard, tennis racket, hair drier, toothbrush.
- **T1 (20, ids 40–59)**: cat, couch, potted plant, bed, tv, laptop, mouse, remote,
  keyboard, cell phone, book, clock, vase, scissors, teddy bear, toaster, hot dog,
  donut, toilet, banana.
- **T2 (20, ids 60–79)**: bottle, wine glass, cup, fork, knife, spoon, bowl, apple,
  sandwich, orange, broccoli, carrot, pizza, cake, dining table, microwave, oven,
  sink, refrigerator, chair.

Class age at final T2: T0 → age 2, T1 → age 1, T2 → age 0
(`age(c,t) = t − stage_learned(c)`).

**Verified (all pass, no problems):** task groups pairwise disjoint; union == the 80
COCO classes; category name↔id bijective; contiguous-id map consistent; class order
matches `g_40_20[0..2]` exactly.

> Caveat carried into Phase 2: T0 class **names/order are identical** to the completed
> 40+40 `g_40_40[0]`, but the 3-group split changes the seeded `random.choice` draw
> sequence, so **stage-0 IMAGES differ** from 40+40. A 40+40 stage-0 checkpoint may
> NOT be reused (see `checkpoint_exposure_and_reuse.md`).

--------------------------------------------------------------------------------
## 3. Generated artifacts (under `PROJECT_ROOT`)

Directory: `data/continual_protocols/loco_coco_40_20_20/`

| File | Purpose |
|---|---|
| `instances_train_stage{0,1,2}.json` | per-stage TRAIN (new-class-only anns, cumulative categories) |
| `instances_val_stage{0,1,2}.json` | per-stage VAL (cumulative anns) |
| `coco_class_texts_stage{0,1,2}.json` | cumulative prompt vocab per stage |
| `stage{0,1,2}_train_image_ids.json` | sorted train image-id lists (+ sha256 in manifest) |
| `protocol_manifest.json` | base generator manifest (counts, source hashes, determinism) |
| `protocol_manifest.yaml` | **immutable frozen manifest** (all Section-5 proofs) |

Generator: `tools/continual/create_incremental_split.py` (the validated N-stage LoCo
reproducer used for 40+40) — dry-run, generate, and `--validate` (determinism)
all pass. Freeze/verify tool: `tools/multistage_gradient_audit/freeze_protocol_manifest.py`.

Complete protocol hash:
`a6bafcd0b7f7c7904d315308c0cb9327f1d26aaa908f33625d49cff34ff2f552`.

--------------------------------------------------------------------------------
## 4. Counts (from the frozen manifest)

Mutually-exclusive assignment (seed 42): 117,266 images; single-group
{T0: 61,129, T1: 8,481, T2: 8,252}; cross-group 39,404.

| Stage | train imgs | train (new) anns | val imgs | val (cum) anns |
|---|---|---|---|---|
| T0 | 75,025 | 461,606 | 3,862 | 22,810 |
| T1 | 21,465 | 66,319 | 4,609 | 28,066 |
| T2 | 20,776 | 114,531 | 4,952 | 36,781 |

Sum of stage train imgs = 117,266 = total assigned ⇒ mutually exclusive
(pairwise overlaps 0&1=0, 0&2=0, 1&2=0).

### Hidden old-object counts by transition (the corruption to repair)

Old-class GT boxes present in a stage's training images but dropped by the
new-class-only policy:

| Transition | target train imgs | kept new GT | hidden OLD GT | by class age | by size (S/M/L) |
|---|---|---|---|---|---|
| T0→T1 | 21,465 | 66,319 | **37,543** | age1=37,543 | 12,357 / 12,689 / 12,497 |
| T1→T2 | 20,776 | 114,531 | **70,876** | age1=27,411, age2=43,465 | 25,528 / 25,726 / 19,622 |

Scientifically important: at T1→T2 the hidden old objects include **both** age-1
(T1) and age-2 (T0) classes, with T0 (age-2) the larger share — this is exactly the
recursive-teacher-aging regime the experiment probes.

--------------------------------------------------------------------------------
## 5. Schedule / fair control

Per-incremental-stage schedule is carried forward unchanged from the completed
`loco_coco_40_40` (20 epochs, close_mosaic@10, batch 16, AdamW lr 2e-4, wd 0.05, 640²,
AMP fp16). yolo_iod uses per-task fine-tuning; the 40+40 project schedule is the
validated matched control and is reused identically for every new matched condition
(Section 2 "do not silently change any control"). Any stage-specific deviation, if
ever required, must be documented before running.
