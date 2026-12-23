"""Write notebooks/visual_phishing_detection.ipynb (unexecuted). usage: python docs/build/make_notebook.py notebooks/visual_phishing_detection.ipynb, then execute it with jupyter nbconvert --execute --inplace"""
import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Cross-Domain Generalization of Screenshot-Based Phishing Detection

**Neural Network Lab (CSE 478), BUBT** · Yousuf Sharif Fahim (22235103226), Nusrat Jahan Tanha (22235103069) · 23 December 2026

This notebook walks through the whole project and shows every result in the report.

**How it is organised.** The heavy work (training about 40 models on a CPU, roughly 4-5 hours) is done by the
scripts in `src/`, run in order by `run_all.sh`. Each script writes its results to `results/`. This notebook
loads those saved results and shows them step by step, so it runs in seconds and does not need the raw datasets.
The raw Phish360 and Phish-IRIS data cannot be redistributed (Phish-IRIS is for academic use only), so it is
not included.

To reproduce everything from scratch: download both datasets into `data/raw/` (see README.md), then run
`bash run_all.sh`.

**Safety.** Only the downloaded datasets were used. No live phishing URL was visited, and no phishing screenshot
is shown here: every figure is an aggregate.
""")

code("""
# Setup: run from the notebooks/ folder or the repo root.
import json, os, sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pandas as pd
from IPython.display import Image, Markdown, display

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
R = ROOT / "results"
SEED = 42  # used everywhere in the project

def show(path, width=850):
    display(Image(filename=str(R / path), width=width))

def ci(df, metric):
    # "0.967 [0.959, 0.974]" from metric, metric_ci_low, metric_ci_high columns
    return df.apply(lambda r: f"{r[metric]:.3f} [{r[metric + '_ci_low']:.3f}, {r[metric + '_ci_high']:.3f}]", axis=1)

print(json.dumps(json.loads((R / "env.json").read_text()), indent=1)[:600])
""")

md("""
## 1. Datasets and data audit (Phase 1)

* **Phish360**: URL, HTML and a 1280x960 screenshot per page, 2020-2023.
* **Phish-IRIS**: screenshots of 14 imitated brands plus an "other" class, 2018. Brands are mapped to *phishing*, "other" to *legitimate*.

Script: `src/build_index.py`.
""")
code("""
summary = json.loads((R / "phase1/dataset_summary.json").read_text())
rows = []
for name, s in summary.items():
    rows.append({"dataset": name, "samples": s.get("samples"),
                 "phishing fraction": s.get("phishing_fraction"),
                 "brands": s.get("n_brands"),
                 "corrupt/missing images": s.get("corrupt_or_missing_images"),
                 "missing HTML": s.get("missing_html")})
display(pd.DataFrame(rows))
show("phase1/class_counts.png", 700)
""")

md("""
### 1.1 Leakage control

Phishing kits are reused, so near-identical pages appear many times. If one copy is in training and another in
test, the score is inflated. We group pages that share a **registered domain** or have a near-identical
**perceptual hash** (pHash, Hamming distance at most 6 bits), and never split a group.

Scripts: `src/dedup.py`, `src/make_splits.py`.
""")
code("""
leak = json.loads((R / "phase1/leakage_report.json").read_text())
# Only the summary counts: the report also lists example domains from the dataset, which we do not republish.
display(pd.Series({k: v for k, v in leak.items() if isinstance(v, (int, float, str))}, name="value").to_frame())
splits = json.loads((R / "phase1/splits_summary.json").read_text())
print(json.dumps(splits, indent=1)[:1200])
""")

md("""
### 1.2 Shortcut check

Can **trivial** image statistics (file size, whiteness, mean colour, aspect ratio...) predict the label? If they
can, a CNN might learn those instead of real phishing cues. Script: `src/shortcut_check.py`.
""")
code("""
sc = json.loads((R / "phase1/shortcut_check.json").read_text())
print(json.dumps(sc, indent=1)[:2000])
show("phase1/shortcut_features.png")
""")
md("""
**Reading it:** on Phish360 the trivial model reaches ROC-AUC about 0.85, mostly from file size and whiteness:
legitimate pages are busy homepages and phishing pages are sparse login forms. On Phish-IRIS it reaches 0.995,
because of image format and aspect ratio. Every later model has to be compared against this floor.
""")

md("""
## 2. URL baseline (Phase 2)

29 lexical features are computed from the URL **string only**; the URL is never fetched. Here is the feature
extractor on two harmless example URLs:
""")
code("""
from src.url_features import url_features

examples = ["https://www.example.com/", "http://secure-login.example-account-verify.xyz/signin/update.php?id=123"]
display(pd.DataFrame([url_features(u) for u in examples], index=["example 1", "example 2"]).T)
""")
code("""
display(pd.read_csv(R / "phase2/metrics_summary.csv"))
display(pd.read_csv(R / "phase2/feature_importance.csv").head(10))
show("phase2/feature_importance.png", 700)
""")

md("""
## 3. Screenshot models (Phase 3)

Screenshots are letterboxed onto a 224x224 canvas (so size and aspect ratio are not a shortcut), with light
augmentation and **no horizontal flips**. Models: a small CNN from scratch, frozen ResNet18 / DeiT-tiny /
MobileNetV3 feature extractors with simple heads, and a fully fine-tuned MobileNetV3-small (3 seeds).

Scripts: `src/preprocess_images.py`, `src/embed_images.py`, `src/train_frozen.py`, `src/train_image.py`.
""")
code("""
m3 = pd.read_csv(R / "phase3/metrics_summary.csv")
display(m3)
show("phase3/model_comparison.png")
show("phase3/learning_curves.png")
""")

md("""
## 4. Fusion: screenshot + URL (Phase 4)

* **Early fusion**: image embedding + URL features into one small MLP.
* **Late fusion**: average the URL (LightGBM) and image (MobileNetV3) probabilities.

Script: `src/train_fusion.py`.
""")
code("""
display(pd.read_csv(R / "phase4/ablation_summary.csv"))
show("phase4/ablation.png")
print("Robustness probe: what happens when one input is missing")
display(pd.read_csv(R / "phase4/robustness_summary.csv"))
""")

md("""
## 5. Final one-time test (Phase 5) — RQ1

The test split was used **once**, here. Intervals are 95% bootstrap confidence intervals.
Script: `src/evaluate.py`.
""")
code("""
final = pd.read_csv(R / "final_in_distribution.csv")
table = pd.DataFrame({
    "model": final["model"] + " (" + final["url_features"] + ")",
    "ROC-AUC [95% CI]": ci(final, "roc_auc"),
    "TPR@1%FPR [95% CI]": ci(final, "tpr_at_1pct_fpr"),
    "precision": final["precision"].round(3), "recall": final["recall"].round(3), "F1": final["f1"].round(3),
})
display(table)
""")
md("""
**RQ1 answer:** screenshot (0.967) and URL (0.961) are statistically tied in ROC-AUC; fusion clearly helps
(late fusion 0.984, catching 77% of phishing at 1% false positives).
""")

md("""
## 6. Generalization (Phase 5) — RQ2 and RQ3

### 6.1 Across datasets (Phish360 <-> Phish-IRIS)
Script: `src/generalization.py`.
""")
code("""
cd = pd.read_csv(R / "phase5/cross_dataset.csv")
display(pd.DataFrame({"train": cd["train_dataset"], "test": cd["test_dataset"], "condition": cd["condition"],
                      "n": cd["n"], "ROC-AUC [95% CI]": ci(cd, "roc_auc"),
                      "TPR@1%FPR": cd["tpr_at_1pct_fpr"].round(3)}))
""")
md("### 6.2 Across languages (trained on English pages only)\nScript: `src/page_language.py` + `src/generalization.py`.")
code("""
display(pd.read_csv(R / "phase5/language_counts.csv").head(10))
cl = pd.read_csv(R / "phase5/cross_language.csv")
display(pd.DataFrame({"trained on": cl["trained_on"], "model": cl["model"], "test group": cl["test_group"],
                      "n": cl["n"], "ROC-AUC [95% CI]": ci(cl, "roc_auc"),
                      "TPR@1%FPR": cl["tpr_at_1pct_fpr"].round(3)}))
show("phase5/generalization.png")
""")
md("""
**RQ2/RQ3 answer:** the screenshot model loses about 0.04-0.06 ROC-AUC on the other dataset and 0.024 on
non-English pages, and roughly half its detection rate at 1% FPR. URL features and fusion are more stable.
A cross-time test inside Phish360 was not possible: the dataset has no per-sample dates.
""")

md("""
## 7. Brand identification (Phase 6) — RQ5 (stretch)

15-class MobileNetV3 on Phish-IRIS, plus an unknown-brand test with three brands held out. Script: `src/brand.py`.
""")
code("""
print(json.dumps(json.loads((R / "phase6/summary.json").read_text()), indent=1))
show("phase6/confusion_matrix.png", 650)
""")

md("""
## 8. What does the model look at? (Phase 7) — RQ4

* **Shortcut-hard pages**: the test pages where the trivial-statistics model is wrong.
* **Grad-CAM** and **occlusion**: where the model's evidence comes from.
* **Border vs centre**: a classifier that only sees the 20-pixel border of the page.

Scripts: `src/explain.py`, `src/robustness.py`.
""")
code("""
sh = pd.read_csv(R / "phase5/final_shortcut_hard.csv")
display(pd.DataFrame({"model": sh["model"], "n": sh["n"], "ROC-AUC [95% CI]": ci(sh, "roc_auc")}))
print("Share of Grad-CAM heat per page region (an even spread would follow the region's area):")
display(pd.read_csv(R / "phase7/region_summary.csv", index_col=0).round(3))
show("phase7/gradcam_mean.png", 750)
show("phase7/occlusion_mean.png", 750)
bc = pd.read_csv(R / "phase7/border_center.csv")
display(pd.DataFrame({"input": bc["input"], "model": bc["model"], "ROC-AUC [95% CI]": ci(bc, "roc_auc")}))
display(pd.read_csv(R / "phase7/confusion_counts.csv"))
""")
md("### 8.1 Robustness to image perturbations")
code("""
rob = pd.read_csv(R / "phase7/robustness.csv")
display(rob.pivot_table(index=["perturbation", "level"], columns="model", values="roc_auc_mean").round(3))
show("phase7/robustness.png")
""")
md("""
**RQ4 answer:** the image model drops from 0.967 to 0.809 on shortcut-hard pages, looks at the lower and
overall layout rather than the logo, and does as well from the page border as from its centre. It mostly
detects a "sparse login-style page", not an imitated brand. Late fusion stays above 0.95 under every perturbation.
""")

md("""
## 9. In-browser demo (Phase 8)

The fine-tuned model is exported to ONNX and runs fully in the browser (onnxruntime-web).
Script: `src/export_onnx.py`; page in `web/`. Int8 quantisation was rejected because accuracy collapsed.
""")
code("""
print(json.dumps(json.loads((R / "phase8/export_check.json").read_text()), indent=1))
print((R / "phase8/parity_test.txt").read_text()[:800])
print("Small live check on 11 genuine pages (illustration, not an evaluation):")
display(pd.read_csv(R / "phase8/legit_pages_scores.csv"))
""")

md("""
## 10. Conclusion

* Screenshot model: ROC-AUC 0.967, on par with URL features (0.961). Late fusion: 0.984, 77% TPR at 1% FPR.
* Much of the screenshot model's skill is a dataset shortcut (sparse login page vs busy homepage): 0.809 on shortcut-hard pages.
* Under dataset or language shift it keeps its ranking but loses about half its strict-threshold detection rate.
* Screenshots are a useful **complementary** signal; benchmarks should include legitimate login pages and report shortcut baselines.

Full write-up: `docs/pdf/project-report.pdf`. Code and results: https://github.com/yousuf-fahim/visual-phishing-detection
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
