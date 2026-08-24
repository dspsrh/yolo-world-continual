#!/usr/bin/env python3
"""Build a self-contained PDF report of the object-crop-replay results
(Section 30 / results notebook, as a document).

Offline & dependency-light: fpdf2 + matplotlib's bundled DejaVu font +
the aggregated CSVs and PNG figures in results/object_crop_replay/.
No LaTeX / pandoc / browser required.

Usage:
  make_report_pdf.py [--results-dir DIR] [--out PDF]
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib
from fpdf import FPDF
from PIL import Image

DEJAVU = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
DEJAVU_B = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")
DEJAVU_I = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Oblique.ttf")

NAVY = (23, 42, 70)
GREEN = (34, 139, 90)
GREY = (90, 90, 90)
LIGHT = (238, 242, 247)


class Report(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "", 7)
        self.set_text_color(*GREY)
        self.cell(0, 6, "Minimal ABR-inspired Object-Crop Replay — YOLOv12s YOLO-World — LoCo COCO 40+40",
                  new_x="LMARGIN", new_y="NEXT", align="C")
        self.set_draw_color(*LIGHT); self.line(15, 18, 195, 18)
        self.ln(4)

    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", "", 7)
        self.set_text_color(*GREY)
        self.cell(0, 6, f"Page {self.page_no()}", align="C")


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def f4(x):
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return str(x)


class Builder:
    def __init__(self, results_dir, out):
        self.rd = results_dir
        self.fig = os.path.join(results_dir, "figures")
        self.out = out
        self.summary = load_csv(os.path.join(results_dir, "summary.csv"))
        self.by_stage = {r["condition"]: r for r in
                         load_csv(os.path.join(results_dir, "summary_by_stage.csv"))}
        self.per_class = load_csv(os.path.join(results_dir, "per_class_comparison.csv"))
        self.pdf = Report(orientation="P", unit="mm", format="A4")
        self.pdf.set_auto_page_break(auto=True, margin=16)
        self.pdf.add_font("DejaVu", "", DEJAVU)
        self.pdf.add_font("DejaVu", "B", DEJAVU_B)
        self.pdf.add_font("DejaVu", "I", DEJAVU_I)

    # ---- text helpers ----
    def h1(self, t):
        p = self.pdf
        if p.get_y() > 250:
            p.add_page()
        p.ln(2); p.set_font("DejaVu", "B", 14); p.set_text_color(*NAVY)
        p.multi_cell(0, 7, t, new_x="LMARGIN", new_y="NEXT")
        p.set_draw_color(*NAVY); p.set_line_width(0.4)
        p.line(15, p.get_y() + 0.5, 195, p.get_y() + 0.5); p.ln(3)

    def h2(self, t):
        p = self.pdf
        p.ln(1); p.set_font("DejaVu", "B", 11); p.set_text_color(*NAVY)
        p.multi_cell(0, 6, t, new_x="LMARGIN", new_y="NEXT"); p.ln(0.5)

    def body(self, t, size=9.5):
        p = self.pdf
        p.set_font("DejaVu", "", size); p.set_text_color(30, 30, 30)
        p.multi_cell(0, 5, t, new_x="LMARGIN", new_y="NEXT"); p.ln(1)

    def bullets(self, items, size=9.5):
        p = self.pdf
        p.set_font("DejaVu", "", size); p.set_text_color(30, 30, 30)
        for it in items:
            x = p.get_x()
            p.multi_cell(0, 5, "•  " + it, new_x="LMARGIN", new_y="NEXT")
        p.ln(1)

    def note(self, t):
        p = self.pdf
        p.set_font("DejaVu", "I", 9); p.set_text_color(*GREY)
        p.multi_cell(0, 5, t, new_x="LMARGIN", new_y="NEXT"); p.ln(1)

    # ---- table ----
    def table(self, headers, rows, widths, align=None, header_fill=NAVY, fs=8.5):
        p = self.pdf
        align = align or ["C"] * len(headers)
        if p.get_y() + 8 + 6 * len(rows) > 275:
            p.add_page()
        p.set_font("DejaVu", "B", fs); p.set_text_color(255, 255, 255)
        p.set_fill_color(*header_fill)
        for h, w, a in zip(headers, widths, align):
            p.cell(w, 7, h, border=0, align=a, fill=True)
        p.ln()
        p.set_font("DejaVu", "", fs); p.set_text_color(20, 20, 20)
        for i, row in enumerate(rows):
            fill = i % 2 == 1
            if fill:
                p.set_fill_color(*LIGHT)
            for val, w, a in zip(row, widths, align):
                p.cell(w, 6, str(val), border=0, align=a, fill=fill)
            p.ln()
        p.ln(2)

    # ---- images ----
    def img_row(self, paths, total_w=180, gap=6, max_h=95):
        p = self.pdf
        paths = [pp for pp in paths if os.path.exists(pp)]
        if not paths:
            return
        n = len(paths)
        w = (total_w - gap * (n - 1)) / n
        dims = []
        for pp in paths:
            with Image.open(pp) as im:
                iw, ih = im.size
            h = w * ih / iw
            dims.append(min(h, max_h))
        row_h = max(dims)
        if p.get_y() + row_h > 278:
            p.add_page()
        y0 = p.get_y()
        x = 15
        for pp, h in zip(paths, dims):
            # center each image vertically in the row band, scale to its h
            with Image.open(pp) as im:
                iw, ih = im.size
            ww = h * iw / ih
            if ww > w:
                ww = w; h = w * ih / iw
            p.image(pp, x=x + (w - ww) / 2, y=y0 + (row_h - h) / 2, w=ww)
            x += w + gap
        p.set_y(y0 + row_h + 3)

    # ================= build =================
    def build(self):
        self.cover()
        self.sec_aggregate()
        self.sec_retention()
        self.sec_newclass()
        self.sec_size()
        self.sec_perclass()
        self.sec_replay_behaviour()
        self.sec_overhead()
        self.sec_caveats()
        self.sec_method()
        self.sec_reproduce()
        os.makedirs(os.path.dirname(os.path.abspath(self.out)), exist_ok=True)
        self.pdf.output(self.out)
        return self.out

    def _agg(self, cond, key):
        r = self.by_stage[cond]
        return f"{float(r[key+'_mean']):.4f} ± {float(r[key+'_std']):.4f}"

    def _d(self, key):
        return (float(self.by_stage["replay"][key + "_mean"])
                - float(self.by_stage["no_replay"][key + "_mean"]))

    def cover(self):
        p = self.pdf
        p.add_page()
        p.ln(6)
        p.set_font("DejaVu", "B", 19); p.set_text_color(*NAVY)
        p.multi_cell(0, 9, "Minimal ABR-inspired Object-Crop Replay\nfor a YOLOv12s-backbone YOLO-World",
                     new_x="LMARGIN", new_y="NEXT", align="C")
        p.set_font("DejaVu", "I", 11); p.set_text_color(*GREY)
        p.multi_cell(0, 6, "Does minimal class-balanced object-crop replay reduce catastrophic forgetting?",
                     new_x="LMARGIN", new_y="NEXT", align="C")
        p.ln(3)
        self.body(
            "Model:  YOLO-World open-vocabulary detector with the YOLOv12s vision backbone "
            "(yolo_world_test), frozen CLIP ViT-B/32 text encoder, text-conditioned contrastive head.\n"
            "Protocol:  LoCo COCO 40+40 class-incremental detection (2 stages), recovered read-only "
            "from yolo_iod (custom g_40_40 class order + mutually-exclusive stage images, seed 42) — "
            "the variant proven by its code and training logs.\n"
            "Conditions (identical except replay):  A = no replay (sequential fine-tuning); "
            "B = A + minimal ABR-inspired object-crop replay.\n"
            "Setup:  seeds 0/1/2 (mean ± std), single NVIDIA A100 80GB, AMP fp16, 20 epochs/stage.")
        self.note(
            "This is a minimal ABR-inspired baseline, NOT a reproduction of ABR. No knowledge "
            "distillation, teacher, pseudo-labels, CPR / IKS / ERD / GDA, or prototype/hard-example "
            "selection is used. The only methodological difference between A and B is object-crop replay.")
        p.ln(2)
        self.h2("TL;DR")
        rows = [
            ["AP_old  (base-40 retention)", self._agg("no_replay", "AP_old"), self._agg("replay", "AP_old"), f"{self._d('AP_old'):+.4f}"],
            ["AP_new  (novel-40)", self._agg("no_replay", "AP_new"), self._agg("replay", "AP_new"), f"{self._d('AP_new'):+.4f}"],
            ["AP_all  (all 80)", self._agg("no_replay", "AP_all"), self._agg("replay", "AP_all"), f"{self._d('AP_all'):+.4f}"],
            ["Forgetting  (↓ better)", self._agg("no_replay", "forgetting"), self._agg("replay", "forgetting"), f"{self._d('forgetting'):+.4f}"],
        ]
        self.table(["Metric", "no replay (A)", "replay (B)", "Δ (B−A)"],
                   rows, [64, 46, 46, 24], align=["L", "C", "C", "C"])
        p.set_font("DejaVu", "B", 10); p.set_text_color(*GREEN)
        p.multi_cell(0, 5.5,
                     "Conclusion: minimal object-crop replay reduces catastrophic forgetting of old "
                     "classes and improves overall AP_all, at negligible cost to new-class learning, "
                     "consistently across all 3 seeds.", new_x="LMARGIN", new_y="NEXT")

    def sec_aggregate(self):
        self.pdf.add_page()
        self.h1("1 · Aggregate results (mean ± std over seeds 0, 1, 2)")
        self.table(
            ["condition", "AP_all", "AP_old", "AP_new", "forgetting ↓"],
            [["no_replay", self._agg("no_replay", "AP_all"), self._agg("no_replay", "AP_old"),
              self._agg("no_replay", "AP_new"), self._agg("no_replay", "forgetting")],
             ["replay", self._agg("replay", "AP_all"), self._agg("replay", "AP_old"),
              self._agg("replay", "AP_new"), self._agg("replay", "forgetting")]],
            [30, 37, 37, 37, 39], align=["L", "C", "C", "C", "C"])
        self.table(
            ["condition", "AP_small", "AP_medium", "AP_large", "train (s)", "peak GPU (MB)"],
            [["no_replay", self._agg("no_replay", "AP_small"), self._agg("no_replay", "AP_medium"),
              self._agg("no_replay", "AP_large"), f"{float(self.by_stage['no_replay']['train_seconds_mean']):.0f}",
              f"{float(self.by_stage['no_replay']['peak_gpu_mb_mean']):.0f}"],
             ["replay", self._agg("replay", "AP_small"), self._agg("replay", "AP_medium"),
              self._agg("replay", "AP_large"), f"{float(self.by_stage['replay']['train_seconds_mean']):.0f}",
              f"{float(self.by_stage['replay']['peak_gpu_mb_mean']):.0f}"]],
            [30, 34, 34, 32, 25, 25], align=["L", "C", "C", "C", "C", "C"])
        self.h2("Effect of replay (B − A)")
        self.bullets([
            f"AP_old: {self._d('AP_old'):+.4f}   (base-class retention)",
            f"AP_new: {self._d('AP_new'):+.4f}   (new-class learning — essentially unchanged)",
            f"AP_all: {self._d('AP_all'):+.4f}   (overall 80-class mean)",
            f"Forgetting: {self._d('forgetting'):+.4f}   (negative = less forgetting)",
            f"By size — AP_large {self._d('AP_large'):+.4f}, AP_medium {self._d('AP_medium'):+.4f}, AP_small {self._d('AP_small'):+.4f}",
        ])
        self.h2("How to read these numbers")
        self.bullets([
            "AP_old = mean AP over the 40 base classes (stage 0), measured after the final stage — the direct retention measure.",
            "AP_new = mean AP over the 40 novel classes (stage 1); AP_all = mean over all 80.",
            "Forgetting = mean over base classes of [AP_c right after it was learned − AP_c after the final stage]; lower is better.",
            "Std across seeds is ≤ 0.002 on every headline metric → the effect is stable, not noise.",
        ])

    def sec_retention(self):
        self.h1("2 · Headline effect — old-class retention & forgetting")
        self.img_row([os.path.join(self.fig, "AP_old.png"),
                      os.path.join(self.fig, "forgetting.png")], max_h=85)
        self.body(
            "AP_old (left): without replay, retention of the 40 base classes collapses to ≈ 0 — after "
            "fine-tuning on novel-only data the text-conditioned detector becomes an almost pure novel-class "
            "detector (textbook catastrophic forgetting). Minimal object-crop replay lifts base-class AP to "
            f"{float(self.by_stage['replay']['AP_old_mean']):.4f}: small in absolute terms, but a recovery "
            "from near-total collapse using only a 100 MB class-balanced crop memory and no distillation.")
        self.body(
            "Forgetting (right): mean forgetting over base classes drops "
            f"{float(self.by_stage['no_replay']['forgetting_mean']):.3f} → "
            f"{float(self.by_stage['replay']['forgetting_mean']):.3f} "
            f"({self._d('forgetting'):+.3f}, ≈ 11% relative). Since stage-0 base AP is ≈ 0.48, replay converts "
            "about a ninth of the otherwise-forgotten performance back into retained detection.")

    def sec_newclass(self):
        self.h1("3 · New-class learning is preserved; overall AP improves")
        self.img_row([os.path.join(self.fig, "AP_new.png"),
                      os.path.join(self.fig, "AP_all.png")], max_h=85)
        self.body(
            "AP_new (left): the 40 novel classes are essentially unchanged "
            f"({float(self.by_stage['no_replay']['AP_new_mean']):.4f} → "
            f"{float(self.by_stage['replay']['AP_new_mean']):.4f}, {self._d('AP_new'):+.4f}). This is the key "
            "fairness check: replay buys back old-class performance without a stability–plasticity tax on new "
            "classes. Both conditions train on identical images/steps; replay only edits samples in place.")
        self.body(
            "AP_all (right): because old-class recovery is almost free of new-class cost, the 80-class mean "
            f"rises {float(self.by_stage['no_replay']['AP_all_mean']):.4f} → "
            f"{float(self.by_stage['replay']['AP_all_mean']):.4f} ({self._d('AP_all'):+.4f}) — a net win "
            "driven entirely by retention.")

    def sec_size(self):
        self.h1("4 · Where replay helps: object size")
        self.img_row([os.path.join(self.fig, "AP_small.png"),
                      os.path.join(self.fig, "AP_medium.png"),
                      os.path.join(self.fig, "AP_large.png")], max_h=70)
        self.table(["size", "no_replay", "replay", "Δ"],
                   [["small", self._agg("no_replay", "AP_small"), self._agg("replay", "AP_small"), f"{self._d('AP_small'):+.4f}"],
                    ["medium", self._agg("no_replay", "AP_medium"), self._agg("replay", "AP_medium"), f"{self._d('AP_medium'):+.4f}"],
                    ["large", self._agg("no_replay", "AP_large"), self._agg("replay", "AP_large"), f"{self._d('AP_large'):+.4f}"]],
                   [30, 50, 50, 30], align=["L", "C", "C", "C"])
        self.body(
            "The benefit is strongly size-dependent: large objects gain most, medium moderately, and small "
            "objects are flat. A stored crop of a large, distinctive object (airplane, bear, train) pastes back "
            "as a clear, learnable positive, whereas small-object crops carry little detail after resize. This "
            "also points to the natural next lever for the baseline: size-aware sampling.")

    def sec_perclass(self):
        self.h1("5 · Per-class effect (base classes)")
        self.img_row([os.path.join(self.fig, "per_class_delta_old.png")], total_w=140, max_h=115)
        old = [r for r in self.per_class if r["membership"] == "old"]
        new = [r for r in self.per_class if r["membership"] == "new"]
        top = sorted(old, key=lambda r: float(r["delta"]), reverse=True)[:10]
        improved = sum(1 for r in old if float(r["delta"]) > 0)
        regressed = sum(1 for r in old if float(r["delta"]) < -1e-6)
        self.h2(f"Top-10 base-class recoveries  (of {improved}/{len(old)} improved, {regressed} regressed)")
        self.table(["class", "no_replay AP", "replay AP", "Δ"],
                   [[r["name"], f4(r["no_replay_AP"]), f4(r["replay_AP"]), f"{float(r['delta']):+.4f}"] for r in top],
                   [45, 45, 45, 25], align=["L", "C", "C", "C"])
        nd = [float(r["delta"]) for r in new]
        worst = min(new, key=lambda r: float(r["delta"]))
        best = max(new, key=lambda r: float(r["delta"]))
        self.body(
            f"Every base class improves-or-holds (none regress). New classes move by only "
            f"{sum(nd)/len(nd):+.4f} on average (min {float(worst['delta']):+.4f} on '{worst['name']}', "
            f"max {float(best['delta']):+.4f} on '{best['name']}'). Biggest recoveries are large/rigid, "
            "high-signal classes (airplane, train, bear, fire hydrant, zebra, giraffe, bus, dog); small/ambiguous "
            "classes (handbag, tie, backpack, car, person) barely move.")

    def sec_replay_behaviour(self):
        self.h1("6 · Replay behaviour (memory & insertions)")
        self.img_row([os.path.join(self.fig, "replay_class_dist_seed0.png"),
                      os.path.join(self.fig, "replay_size_dist_seed0.png")], max_h=70)
        self.bullets([
            "Bounded, class-balanced memory: the stage-0→stage-1 snapshot fills a 100 MB crop-image payload "
            "budget with random class-balanced selection over all 40 base classes (per-class counts within ±1).",
            "Insertions: old-object crops are pasted at low overlap (IoU-gated vs existing GT and vs other "
            "replay boxes) with the correctly transformed object box + old-class label; targets in native YOLO format.",
            "The memory is an immutable snapshot built after stage 0 and used unchanged through stage 1 "
            "(no future-class leakage, no mid-stage updates).",
        ])

    def sec_overhead(self):
        self.h1("7 · Cost / overhead")
        self.img_row([os.path.join(self.fig, "train_seconds.png"),
                      os.path.join(self.fig, "peak_gpu_mb.png")], max_h=75)
        nr = float(self.by_stage["no_replay"]["train_seconds_mean"])
        rp = float(self.by_stage["replay"]["train_seconds_mean"])
        self.bullets([
            f"Training time: stage-1 training rose ~{(rp-nr)/nr*100:+.0f}% ({nr:.0f} → {rp:.0f} s) from extra "
            "CPU-side crop decode/paste; NO extra optimizer steps or batches are added (identical steps).",
            "GPU memory: essentially unchanged (~1.0 GB peak-allocated) — replay is a CPU data-augmentation.",
            "Storage: one 100 MB crop payload per seed/stage snapshot (+ small manifest/metadata).",
        ])

    def sec_caveats(self):
        self.h1("8 · Threats to validity & honest caveats")
        self.bullets([
            "Backbone-init leakage (absolute numbers only): stage 0 starts from the Ultralytics COCO-detection-"
            "pretrained YOLOv12s backbone, so absolute AP is inflated. This is identical across A and B and all "
            "stages, so it does NOT confound the controlled A-vs-B replay comparison.",
            "Minimal by design: 100 MB memory, random class-balanced selection, single rectangular copy-paste, "
            "no distillation — hence modest absolute AP_old; this isolates the marginal effect of object-crop replay.",
            "Forgetting eval sets: AP at introduction (stage-0 val) vs final (stage-1 val) use slightly different "
            "cumulative val image sets, as in the recovered protocol.",
            "Replay-stats snapshot reflects per-epoch worker snapshots rather than the 20-epoch cumulative total.",
            "Scope: two-stage LoCo COCO 40+40, one architecture (YOLOv12s YOLO-World), three seeds.",
        ])

    def sec_method(self):
        self.h1("9 · Method origin, attribution & exclusions")
        self.body(
            "Taken from Augmented Box Replay (Liu et al., ICCV 2023): store foreground GT object crops of old "
            "classes; paste them into current-stage images with transformed old-class boxes + labels; keep a "
            "bounded replay memory to reduce the foreground-shift problem of whole-image replay.")
        self.body(
            "Deliberately excluded (to isolate object-crop replay alone): ABR prototype box selection, class-"
            "feature prototypes, beta-MixUp box replay, four-box Mosaic replay, Attentive RoI / RoI distillation, "
            "Faster-R-CNN components — and all CL mechanisms: knowledge distillation, teachers, pseudo-labels, "
            "CPR, IKS, ERD, GDA, prototype/hard-example/uncertainty/gradient selection, importance regularisation.")
        self.body(
            "YOLO-specific adaptations: replay is a data-pipeline transform inserted after geometric augmentation "
            "and before RandomLoadText; native YOLO targets; a dedicated RNG (seeded by experiment/stage/epoch/"
            "worker/image) so replay never perturbs normal-augmentation randomness; cumulative text prompts.")
        self.note(
            "Only the protocol (LoCo COCO 40+40) was recovered from yolo_iod; none of its CL code was used, and "
            "yolo_iod was treated strictly read-only (verified unchanged). See docs/object_crop_replay/"
            "method_origin.md, incremental_protocol.md, repository_audit.md.")

    def sec_reproduce(self):
        self.h1("10 · Reproduction & artifacts")
        self.body(
            "Master run: runs/object_crop_replay/master_20260721_034448/ (11/11 phases complete; "
            "YOLO_IOD_ROOT verified unchanged; all writes under $HOME).")
        self.h2("Regenerate tables/plots + this PDF")
        self.body(
            "source scripts/object_crop_replay/project_env.sh && source .venv-object-crop-replay/bin/activate\n"
            "python scripts/object_crop_replay/summarize_results.py \\\n"
            "    --master-run-dir runs/object_crop_replay/master_20260721_034448 \\\n"
            "    --out results/object_crop_replay --seeds 0,1,2\n"
            "python scripts/object_crop_replay/make_report_pdf.py", size=8.5)
        self.h2("Re-run the whole experiment (detached, ~1.2–1.4 days on one A100)")
        self.body(
            "bash scripts/object_crop_replay/setup_venv.sh\n"
            "bash scripts/object_crop_replay/launch_detached.sh\n"
            "bash scripts/object_crop_replay/status.sh <master-run-dir>", size=8.5)
        self.h2("Key files")
        self.bullets([
            "Protocol: configs/continual/protocols/loco_coco_40_40.yaml",
            "Conditions: configs/continual/yolov12s_world_{no_replay,object_replay}.yaml (identical except replay)",
            "Aggregated: results/object_crop_replay/{summary,summary_by_stage,per_class_comparison}.csv, figures/",
            "Notebook: results/object_crop_replay/Object_Crop_Replay_results_summary.ipynb",
            "Replay previews: artifacts/object_crop_replay_preview/index.html (50 examples, 0 flags)",
        ])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    default_rd = os.path.abspath(os.path.join(here, "..", "..", "results", "object_crop_replay"))
    ap.add_argument("--results-dir", default=default_rd)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.results_dir, "Object_Crop_Replay_report.pdf")
    path = Builder(args.results_dir, out).build()
    print(f"[make_report_pdf] wrote {path} ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    raise SystemExit(main())
