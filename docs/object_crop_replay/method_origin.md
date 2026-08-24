# Method Origin, Attribution and Scope

## What this is
A **minimal ABR-inspired object-crop replay baseline**. Consistently referred
to as *"minimal ABR-inspired object-crop replay"* or *"ABR-inspired
object-crop replay baseline"*. **This is NOT a reproduction of ABR.**

Primary inspiration:
> **Augmented Box Replay: Overcoming Foreground Shift for Incremental Object
> Detection.** Liu et al., ICCV 2023.

## 1. Ideas originating from ABR (used here)
- Store **foreground object crops** of previously-learned classes rather than
  whole old images.
- **Insert** old-object crops into current-stage training images.
- Add the corresponding **transformed old-class bounding boxes and labels**.
- Maintain a **bounded replay memory**.
- Reduce the **foreground-shift** problem associated with whole-image replay.

Implemented (only): GT old-object crop extraction; bounded object-crop memory;
random class-balanced crop selection; low-overlap rectangular copy-paste
replay; correct transformed object-box insertion; correct class-label
insertion; replay-memory accounting and validation.

## 2. Simplifications made for this experiment (NOT in ABR / deliberately excluded)
- **No** ABR prototype box selection.
- **No** ABR class-feature prototypes.
- **No** ABR beta-distributed MixUp box replay.
- **No** ABR four-box Mosaic replay.
- **No** ABR Attentive RoI Distillation / RoI-specific distillation.
- **No** Faster R-CNN-specific components.
- Selection is **random class-balanced** only (no herding/uncertainty/
  hard-example/prototype/gradient/feature selection).
- Replay is a single rectangular copy-paste (no MixUp, no replay-Mosaic in
  this phase).

## 3. YOLO-specific adaptations
- Replay is a **data-pipeline transform** inserted into the YOLO-World /
  mmyolo pipeline **after geometric composition (Mosaic/affine/MixUp/flip)
  and before `RandomLoadText`** (so labels remain in the cumulative vocab
  space and are picked up as positives). See `implementation.md`.
- Targets are returned in the **exact existing YOLO format**
  (`gt_bboxes` + `gt_bboxes_labels`), so the assigner/loss are unchanged.
- The YOLO-World head is **text-conditioned** (contrastive), so "vocabulary
  expansion" is handled by cumulative text prompts, not a resized classifier.
- Crops are stored/loaded in **BGR** (mmcv/cv2 native) so pasted pixels match
  the training image channel order; PNGs round-trip and remain viewable.

## 4. General research-engineering safeguards (NOT attributed to ABR)
These are engineering choices, **not** methodological contributions of ABR:
Python venv setup; detached OS-level execution; byte-accurate memory
accounting; extensive logging; unit tests; GPU monitoring; resume support;
checkpoint-provenance analysis; context-padding options; deterministic
identifiers; multi-seed experimentation; Cursor-independent execution;
`$HOME`-directory write restrictions.

## Code provenance / licensing
- The replay code (`src/object_crop_replay/*`), protocol tools
  (`tools/continual/*`), pipeline and detached tooling
  (`scripts/object_crop_replay/*`) and tests are **independently written**
  for this experiment (no code copied from the ABR repository).
- The base model, configs, data pipeline and training loop are the existing
  `yolo_world_test` stack (YOLO-World / MMYOLO, **GPL-3.0**; Ultralytics
  backbone weights **AGPL-3.0**; OpenMMLab/Transformers **Apache-2.0**),
  reused via import — see `yolo_world_test/README.md` §9.
- The **protocol only** (class order, stage split, filtering, evaluation,
  schedule) was recovered by reading `yolo_iod` (READ-ONLY); no YOLO-IOD
  continual-learning code was copied or used (see `repository_audit.md`).
- No incompatible licensed code was copied. Where ideas were adapted from
  ABR, they are described as adapted, not original.
