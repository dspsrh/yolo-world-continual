# Old-object label repair x object-crop replay -- results

Seeds: [0, 1, 2]. Mean +/- std over seeds; paired factorial design.

> Absolute numbers carry the COCO-pretrained continual-adaptation
> exposure caveat (init = Ultralytics COCO-80 detection pretrain);
> the A/B/C/D comparison is controlled (identical exposure).

## Headline (fixed evaluation, cumulative prompt)

| Condition | AP_old | AP_new | AP_all | F_fixed | AP_old_S | AP_old_M | AP_old_L | comp_gap |
|---|---|---|---|---|---|---|---|---|
| A (no_replay) | 0.0003±0.0002 | 0.4305±0.0004 | 0.2139±0.0002 | 0.4815±0.0013 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0006±0.0004 | 0.0000±0.0000 |
| B (replay) | 0.0573±0.0007 | 0.4276±0.0003 | 0.2402±0.0004 | 0.4246±0.0020 | 0.0117±0.0012 | 0.0391±0.0042 | 0.1591±0.0067 | -0.0001±0.0000 |
| C (label_repair) | 0.4366±0.0012 | 0.4241±0.0021 | 0.4280±0.0010 | 0.0452±0.0020 | 0.2787±0.0043 | 0.5051±0.0022 | 0.5949±0.0094 | 0.0002±0.0000 |
| D (replay+label_repair) | 0.4260±0.0025 | 0.4236±0.0013 | 0.4227±0.0015 | 0.0558±0.0036 | 0.2525±0.0065 | 0.4889±0.0030 | 0.5955±0.0068 | 0.0002±0.0000 |
| J (joint_upper_bound) | 0.4829±0.0005 | 0.4152±0.0009 | 0.4477±0.0004 | -0.0010±0.0010 | 0.3300±0.0011 | 0.5471±0.0027 | 0.6508±0.0021 | 0.0001±0.0001 |

See `factorial_interactions.csv` for I = D - B - C + A, `summary_by_seed.csv` for paired per-seed values, and `efficiency_and_storage.csv`.

Incomplete conditions (seeds found): A=3, B=3, C=3, D=3, J=3
