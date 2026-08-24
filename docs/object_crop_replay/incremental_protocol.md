# Class-Incremental Protocol (recovered from yolo_iod)

## Chosen protocol: LoCo COCO 40+40 (the proven one)
`yolo_iod` contains two COCO 40+40 variants. Per Section 8.2 ("COCO vs LoCo
COCO"; "prefer the protocol proven by my existing code and logs"; choose the
protocol with **reproducible logs**), we use **LoCo COCO 40+40**:

| variant | class order | split gen | logs / runs | chosen |
|---|---|---|---|---|
| **LoCo COCO 40+40** | custom `g_40_40` | active (`loco_coco_split.py`) | `work_dirs/yolo_iod_loco_coco_40_40_{task0,stage1,task1}` (+ **`_y12`**) | ✅ |
| traditional COCO 40+40 | COCO natural order | **commented out** in `coco2017_split.py` | none | ✗ |

Notably `yolo_iod` even has a **yolo12 backbone** LoCo variant (`*_y12`),
directly relevant to this YOLOv12s experiment.

## Source of the protocol (READ-ONLY recovery + verification)
- `~/cv_proj/yolo_iod/YOLO-IOD/script/loco_coco_split.py`:
  - `random.seed(42)`; `g_40_40` defines the **custom** class order.
  - Each train image with objects is assigned to **exactly one** stage via
    `random.choice(list(groups))` in source-image order → **mutually-exclusive
    stage images**; other-stage annotations on an assigned image are dropped.
  - VAL is **cumulative**; category ids remapped to contiguous per stage.
- On-disk clean split `data/coco/loco_annotations/40+40(order)/`
  (`instances_train2017_part{0,1}.json`, `loco_class_cats_stage{0,1}.json`).
- Our regeneration (`create_incremental_split.py`, seed 42, source order)
  reproduces the **exact proven partition sizes**: stage0 train **76,689**
  imgs, stage1 train **40,577** imgs, **0 shared** train images — matching
  yolo_iod's on-disk split.

> Only the **protocol** is used. **None** of yolo_iod's CL mechanisms (KD,
> CPR, IKS/importance, GPS loop, unknown pseudo-labels, dual-teacher,
> `YOLOWorldUnHead`, pseudo-label-augmented `_ps`/`_cls_out` jsons) are used.

## Dataset
- COCO 2017 images at `~/yolo_world_test/data/coco` (train2017/val2017), split
  by the LoCo policy into mutually-exclusive stage sets.

## Stages, classes, IDs (LoCo `g_40_40`)
- **2 stages** (implementation supports >2).
- **Stage 0 (base, contiguous 0–39):** `person, bicycle, car, motorcycle,
  airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign,
  parking meter, bench, bird, dog, horse, sheep, cow, elephant, bear, zebra,
  giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis,
  snowboard, sports ball, kite, baseball bat, baseball glove, skateboard,
  surfboard, tennis racket, hair drier, toothbrush`.
- **Stage 1 (novel, contiguous 40–79):** `cat, bottle, wine glass, cup, fork,
  knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot,
  hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table,
  toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven,
  sink, refrigerator, book, clock, vase, scissors, teddy bear, toaster`.
- vs traditional COCO order: LoCo moves `cat`+`bottle` to novel and puts
  `hair drier`+`toothbrush` in base.
- **Contiguous id = index in cumulative order** (base first, novel appended).
  Old-class ids stay **stable** across stages → replay crops valid, checkpoints
  load across vocab expansion. **Original COCO category IDs preserved** (our
  convention) for evaluation mapping.

## Data per stage (`tools/continual/create_incremental_split.py`)
- **Train:** images **assigned to this stage** (mutually exclusive, seed 42);
  annotations filtered to **this stage's new classes only** (old objects on
  assigned images are unlabelled — no pseudo-labels, Section 9.2); categories =
  **cumulative** (so contiguous label space is cumulative).
- **Val:** images with ≥1 **cumulative** object; cumulative annotations;
  categories cumulative.
- Generated counts: stage0 train 76,689 imgs / 468,504 anns; stage1 train
  40,577 imgs / 227,713 anns; **0 shared** train images; val0 3,862 imgs,
  val1 4,952 imgs.
- Assignment stats (seed 42): 61,129 single→stage0, 25,269 single→stage1,
  30,868 cross-group images each assigned to exactly one stage.

## Initialization / stage transition
- **Stage 0 init:** YOLOv12s backbone from Ultralytics COCO-pretrained
  `data/weights/yolo12s.pt`, neck/head random, CLIP ViT-B/32 frozen (base
  model's own init). **Stage t init:** load completed stage t-1 checkpoint.
- Full-COCO fine-tuned checkpoints are **not** used as init (see
  `repository_audit.md` §leakage).

## Vocabulary behaviour
- Both conditions use the **cumulative** vocabulary at every stage
  (`coco_class_texts_stage{t}.json`) → identical class vocabulary between A and
  B (only replay differs). `RandomLoadText` with `num_neg_samples=(K,K)`,
  `max_num_samples=K` (K=cumulative) → every sample carries all cumulative
  prompts; old classes are negatives in A, replayed positives in B.

## Evaluation & forgetting
- `mmdet.CocoMetric(classwise=True)` on the cumulative val json; per-category
  AP from COCOeval. **AP_old/AP_new/AP_all** over the exact protocol class
  sets. **forgetting(c) = AP_c after c learned − AP_c after final stage**
  (mean over old classes). Also AP50/75, AP_small/medium/large, per-class AP.

## Leakage limitations / differences from yolo_iod
- Backbone init is COCO-detection-pretrained (Ultralytics): generic exposure —
  a documented threat to **absolute** AP, identical across A/B/stages so it
  does not confound the replay comparison. LoCo's mutually-exclusive images
  give **cleaner** forgetting attribution than overlapping-image COCO.
- We use YOLOv12s-backbone YOLO-World (not YOLO-IOD's X + UnHead) and **no**
  KD/CPR/IKS/GPS/unknown/pseudo-label machinery. Protocol (LoCo classes/split/
  mutual-exclusion/filtering/eval/schedule) matches; per-image partition is a
  faithful seed-42 reproduction (matches proven partition sizes).
