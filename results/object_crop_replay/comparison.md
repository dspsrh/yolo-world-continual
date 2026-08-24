# Minimal ABR-inspired Object-Crop Replay -- Results

Model: YOLO-World with YOLOv12s backbone (yolo_world_test).
Protocol: COCO 40+40 class-incremental (2 stages), recovered from yolo_iod.
Seeds completed: [0, 1, 2]

> The ONLY methodological difference between conditions is minimal
> ABR-inspired object-crop replay. No KD/CPR/IKS/ERD/GDA/teacher/
> pseudo-labels are used.

## Aggregate (mean +/- std over seeds)

| condition | AP_all | AP_old | AP_new | forgetting | AP_s | AP_m | AP_l | train_s | peak_gpu_MB |
|---|---|---|---|---|---|---|---|---|---|
| no_replay | 0.2139±0.0002 | 0.0003±0.0002 | 0.4274±0.0005 | 0.4816±0.0012 | 0.1042±0.0049 | 0.2297±0.0005 | 0.3003±0.0009 | 14323 | 1009 |
| replay | 0.2402±0.0004 | 0.0552±0.0007 | 0.4251±0.0003 | 0.4267±0.0020 | 0.1025±0.0041 | 0.2480±0.0019 | 0.3747±0.0029 | 16986 | 1011 |

## Effect of replay (replay - no_replay)

- AP_old: +0.0549
- AP_new: -0.0023
- AP_all: +0.0263
- forgetting: -0.0549 (negative = less forgetting)

## Conclusion (stated conservatively)

- Replay REDUCES mean forgetting of old classes (-0.0549).
- Old-class retention (AP_old) improves with replay (+0.0549).
- New-class learning (AP_new) change: -0.0023 (acceptable).
- Overall AP_all change: +0.0263.
- Interpret absolute numbers with the documented leakage caveat (COCO-pretrained backbone init); the A-vs-B comparison is controlled.

## Figures

See `figures/` (AP_old/new/all, forgetting, size APs, per-class delta, replay distributions, training time, peak GPU memory).
