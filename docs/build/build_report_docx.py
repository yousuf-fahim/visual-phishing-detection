"""Build the submission report (.docx) from the proposal template.

Keeps the template's cover page (logo, title, team table, supervisor) and its
paragraph formats, changes "PROJECT PROPOSAL" -> "PROJECT REPORT" and the date,
and replaces the body with the final report. All numbers are copied from
docs/report.md, which takes them from results/ (produced by src/ scripts).

usage: python -I docs/build/build_report_docx.py TEMPLATE.docx REPO_ROOT OUT.docx
"""
import copy
import re
import sys
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

TEMPLATE, REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FONT = "Times New Roman"
DATE = "23 December, 2026"

d = docx.Document(str(TEMPLATE))
P = d.paragraphs

# ---------- cover page edits ----------
for p in P[:18]:
    for r in p.runs:
        if r.text == "PROJECT PROPOSAL":
            r.text = "PROJECT REPORT"
        if r.text.startswith("Submission Date:"):
            r.text = f"Submission Date: {DATE}"

# ---------- prototypes from the template body ----------
proto = {
    "h1": copy.deepcopy(P[18]._p),     # "1. Needs/Problems" (Heading 3, 18pt)
    "body": copy.deepcopy(P[19]._p),   # justified 12pt body
    "label": copy.deepcopy(P[23]._p),  # "Primary Goal: ..." body with bold lead
    "h2": copy.deepcopy(P[54]._p),     # bold 14pt sub-heading
    "bullet": copy.deepcopy(P[25]._p), # "•" bullet
    "dot": copy.deepcopy(P[44]._p),    # "●" bullet with bold label
    "sub": copy.deepcopy(P[35]._p),    # "○" sub-bullet
    "ref": copy.deepcopy(P[112]._p),   # numbered reference
}
head_size = {"h1": 18, "h2": 14}

# ---------- remove the old body (keep cover = paragraphs 0..17 + cover table) ----------
body = d.element.body
cut = P[17]._p
started = False
for el in list(body):
    if started and el.tag != qn("w:sectPr"):
        body.remove(el)
    if el is cut:
        started = True
sectPr = body.find(qn("w:sectPr"))


def _append(el):
    sectPr.addprevious(el)
    return el


def _clean(el):
    """Drop runs, bookmarks etc. from a cloned paragraph, keep its pPr."""
    for child in list(el):
        if child.tag != qn("w:pPr"):
            el.remove(child)
    return el


def _runs(par, text, size, bold_all=False, italic=False):
    """Add runs to par; **x** marks bold spans."""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        r = par.add_run(part)
        r.font.name = FONT
        r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
        r.font.size = Pt(size)
        r.bold = bold_all or (i % 2 == 1)
        r.italic = italic


def para(kind, text, size=12, italic=False, align=None):
    el = _append(_clean(copy.deepcopy(proto[kind])))
    p = docx.text.paragraph.Paragraph(el, d._body)
    _runs(p, text, head_size.get(kind, size), bold_all=kind in ("h1", "h2"), italic=italic)
    if align is not None:
        p.alignment = align
    if kind in ("h1", "h2"):
        p.paragraph_format.keep_with_next = True
    return p


def page_break():
    p = docx.text.paragraph.Paragraph(_append(OxmlElement("w:p")), d._body)
    p.add_run().add_break(WD_BREAK.PAGE)


def spacer():
    para("body", "")


def figure(rel_path, caption, width_cm=15.0):
    p = docx.text.paragraph.Paragraph(_append(OxmlElement("w:p")), d._body)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(REPO / rel_path), width=Cm(width_cm))
    c = para("body", caption, size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    c.paragraph_format.space_after = Pt(10)


def _borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "808080")
        b.append(e)
    tblPr.append(b)


def _shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), fill)
    tcPr.append(s)


def table(header, rows, caption, widths=None, size=10, bold_rows=()):
    """rows: list of lists of str. First column left-aligned, others centered."""
    cap = para("body", caption, size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    cap.paragraph_format.keep_with_next = True
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _borders(t)
    for ri, row in enumerate([header] + rows):
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            bold = ri == 0 or (ri - 1) in bold_rows
            _runs(p, val, size, bold_all=bold)
            if ri == 0:
                _shade(cell, "E8EEF7")
            if widths:
                cell.width = Cm(widths[ci])
    # header row repeats across pages
    trPr = t.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)
    sectPr.addprevious(t._tbl)
    after = para("body", "", size=6)
    after.paragraph_format.space_after = Pt(4)


# ==================== CONTENT ====================
# (the cover's last paragraph already ends with a page break)

para("h1", "Abstract")
para("body",
     "We study visual phishing detection with convolutional neural networks on two public datasets: "
     "Phish360 (10,748 URL/HTML/screenshot triplets, 2020-2023) and Phish-IRIS (2,849 screenshots of 14 "
     "imitated brands plus other pages, 2018). We compare a screenshot classifier with a URL-feature baseline "
     "and their fusion, and then test how far the screenshot model generalizes and what it relies on. On a "
     "leakage-controlled Phish360 test split, a fine-tuned MobileNetV3-small reaches ROC-AUC **0.967**, a "
     "LightGBM URL model **0.961**, and late fusion of the two **0.984**. At a 1% false-positive rate, fusion "
     "catches 77% of phishing pages, against 59% for URL features alone and 47% for the screenshot alone.")
para("body",
     "However, trivial image statistics (file size, whiteness, mean colour) already reach ROC-AUC 0.853 on "
     "Phish360 and 0.995 on Phish-IRIS. On the 288 test pages where those statistics point the wrong way, the "
     "screenshot model falls to 0.809. Grad-CAM, occlusion and error analysis agree: the model mostly detects a "
     "\"sparse login-style page\" rather than an imitated brand. Under distribution shift the screenshot model "
     "loses about 0.04-0.06 ROC-AUC across datasets (0.931 and 0.910) and across languages (0.964 to 0.940), and "
     "roughly half of its detection rate at a 1% false-positive rate. URL features and fusion are more stable. "
     "Our contribution is this generalization and shortcut analysis, not a new architecture.")
spacer()

para("h1", "1. Introduction")
para("body",
     "Phishing pages imitate the look of trusted brands, so detecting them from screenshots is attractive: an "
     "attacker can change a URL cheaply, but a page must still look like the brand it copies to fool a victim. "
     "Published screenshot classifiers report accuracies in the high 90s on standard datasets. High "
     "in-distribution accuracy, however, says little about whether a model has learned phishing cues or merely "
     "regularities of how a dataset was collected. This report presents the completed study proposed earlier "
     "in the semester. It answers five research questions:")
for t in [
    "**RQ1.** Does a screenshot classifier beat URL features, and does fusing both help?",
    "**RQ2.** Does a detector trained on one era or dataset hold up on another (Phish-IRIS 2018 vs Phish360 2020-2023)?",
    "**RQ3.** Does it generalize across page languages (train on English, test on non-English)?",
    "**RQ4.** What visual cues does it rely on, and does it use shortcuts?",
    "**RQ5 (stretch).** Can it identify the imitated brand and reject brands it has never seen?",
]:
    para("bullet", t)
spacer()

para("h1", "2. Objectives and Outcomes")
para("body", "The table below compares what the proposal planned with what was delivered.")
table(["Proposal objective", "Status", "Outcome"], [
    ["Leakage-controlled data audit and splits", "Done", "Grouped splits by domain and near-duplicate cluster; zero groups cross splits"],
    ["URL baseline (LogReg, LightGBM, MLP)", "Done", "Best ROC-AUC 0.971 (validation)"],
    ["Screenshot models (small CNN, ResNet18, MobileNetV3)", "Done", "MobileNetV3 fine-tuned best: 0.967; ResNet18 used frozen (CPU limit)"],
    ["Early and late fusion ablation", "Done", "Late fusion best: 0.984 test ROC-AUC"],
    ["Cross-dataset generalization", "Done", "0.931 and 0.910 ROC-AUC under shift"],
    ["Cross-language generalization", "Done", "Image model drops 0.024 AUC; TPR@1%FPR halves"],
    ["Cross-time generalization", "Not possible", "Phish360 has no per-sample dates"],
    ["Grad-CAM, occlusion, shortcut check", "Done", "Model relies on page density, not brand cues"],
    ["Stretch: brand identification", "Done", "Accuracy 0.872; unknown-brand AUROC 0.828"],
    ["Optional: in-browser demo", "Done", "Static page with onnxruntime-web; runs offline"],
], "Table 1. Planned objectives and their outcomes.", widths=[6.2, 2.3, 7.5])

para("h1", "3. Related Work")
para("body",
     "Visual similarity has long been used for phishing detection. **VisualPhishNet** (Abdelnabi et al., 2020) "
     "learns a similarity metric between a page screenshot and a list of protected brands. **Phishpedia** "
     "(Lin et al., 2021) detects and matches brand logos and checks them against the page's domain, and "
     "**PhishIntention** (Liu et al., 2022) adds detection of credential-requesting pages. **Phish-IRIS** "
     "(Dalgic et al., 2018) introduced the brand-labelled screenshot dataset we use. The Phish360 authors "
     "(Almakhamreh and Bozkir, 2026) released Phish360 together with **CrossPhire**, a jointly trained multimodal "
     "(URL, HTML, screenshot) detector. Multimodal fusion on Phish360 is therefore not new, and we do not claim it "
     "as a contribution; our fusion experiment serves the generalization and shortcut analysis.")
para("body",
     "Methodologically we build on transfer learning with ImageNet-pretrained backbones (ResNet, MobileNetV3, "
     "DeiT), gradient boosting (LightGBM), Grad-CAM, and the **shortcut learning** perspective of Geirhos et al. "
     "(2020): deep networks often solve a benchmark through an unintended, easier signal.")
spacer()

para("h1", "4. Datasets and Data Preparation")
para("label",
     "**Phish360 (primary): **10,748 samples, 6,416 legitimate and 4,332 phishing across 46 imitated brands. Each "
     "sample has a URL, the raw HTML and a 1280x960 screenshot. No images were corrupt and ten HTML files were "
     "missing. There are no per-sample dates or language fields. Labels were taken from folder names, because 86 "
     "label files were empty and 8 held invalid values.")
para("label",
     "**Phish-IRIS (secondary): **2,849 screenshots in 15 classes: 14 brands (1,452 images, mapped to phishing) "
     "and \"other\" (1,397, mapped to legitimate, following the authors). Our copy is a Kaggle mirror missing 3 of "
     "the original images. There are no URLs or HTML.")
para("h2", "4.1 Leakage Control")
para("body",
     "Phishing kits are mass-deployed, so near-identical pages recur. We computed a 64-bit perceptual hash (pHash) "
     "of every screenshot, linked pairs within a Hamming distance of 6 bits, and also linked samples sharing a "
     "registered domain (parsed offline from the URL string). Connected components form leakage groups. "
     "Phish360's official split leaks: **429 of its 2,771 test samples (15.5%)** share a group with its training "
     "portion. We therefore built our own grouped, label-stratified 70/15/15 splits (seed 42) with zero groups "
     "crossing splits: 7,451 / 1,591 / 1,590 pages. 97 near-duplicate clusters are shared between the two "
     "datasets; they are removed from cross-dataset tests. The test split was used once, in the final evaluation.")
para("h2", "4.2 Shortcut Check")
para("body",
     "A LightGBM model on nine trivial statistics (width, height, aspect ratio, file size, mean R/G/B, fraction "
     "of white pixels, grey-level standard deviation, JPEG flag) predicts the label surprisingly well under "
     "grouped cross-validation:")
table(["Dataset", "Trivial-feature ROC-AUC", "TPR @ 1% FPR", "Strongest single cues"], [
    ["Phish360", "0.850", "0.265", "file size (inverted), whiteness"],
    ["Phish-IRIS", "**0.995**", "0.880", "aspect ratio, JPEG flag"],
], "Table 2. Shortcut check: how well trivial image statistics predict the label.", widths=[3, 4, 3, 6])
para("body",
     "On Phish360 the signal is **page density**: legitimate samples are mostly busy homepages, phishing samples "
     "mostly sparse login forms. On Phish-IRIS, most \"other\" images are square JPEGs and most brand pages are "
     "wide PNGs. We also excluded 168 near-blank screenshots (155 of them phishing), which are failed page loads.")
figure("results/phase1/shortcut_features.png", "Figure 1. Trivial image statistics by label on Phish360.", 14)

para("h1", "5. Methodology")
para("dot",
     "**Image preprocessing: **Each screenshot is resized (Lanczos) and letterboxed onto a 224x224 canvas, keeping "
     "its aspect ratio. Phish-IRIS images are first top-cropped to Phish360's 4:3 shape, so the band width cannot "
     "leak aspect ratio. A second variant keeps only the top half of the page. Augmentation is light (crops, colour "
     "jitter, blur, JPEG re-compression) with **no horizontal flips**, because layout carries meaning.")
para("dot",
     "**Image models: **(a) a small CNN trained from scratch (4 conv blocks, 0.39M parameters); (b) MobileNetV3-small, "
     "ImageNet-pretrained and fully fine-tuned (AdamW, cosine schedule, early stopping on validation ROC-AUC, at most "
     "15 epochs); (c) frozen ResNet18, DeiT-tiny and MobileNetV3 feature extractors with logistic-regression or MLP "
     "heads. Training ran on a 6-core CPU without a GPU.")
para("dot",
     "**URL baseline: **29 lexical features from the URL string only (lengths, character ratios, subdomain count, "
     "entropy, suspicious words, TLD, path structure), with logistic regression, LightGBM and a 2-layer MLP. URLs "
     "are never fetched.")
para("dot",
     "**Fusion: **Early fusion concatenates a standardised image embedding with the URL features and trains a "
     "2-layer MLP. Late fusion averages the URL (LightGBM) and image (MobileNetV3) probabilities, with no fitted weights.")
para("dot",
     "**Explainability and robustness: **Grad-CAM on the last MobileNetV3 block; occlusion with a 32x32 grey patch "
     "on a 7x7 grid; classifiers trained on only the outer 20-pixel border or only the centre; six perturbations at "
     "five severities.")
para("dot",
     "**Metrics: **precision, recall and F1 at threshold 0.5; ROC-AUC; and the true-positive rate at a 1% "
     "false-positive rate (TPR@1%FPR), because wrongly flagging legitimate sites is costly. Headline results are "
     "means over three seeds (42, 43, 44); test intervals are 95% bootstrap confidence intervals.")
spacer()

para("h1", "6. Results")
para("h2", "6.1 RQ1: Screenshot vs URL vs Fusion")
table(["Model (validation)", "ROC-AUC", "TPR@1%FPR", "F1"], [
    ["URL, logistic regression", "0.962", "0.544", "0.866"],
    ["URL, LightGBM", "0.970 ± 0.001", "0.631 ± 0.014", "0.884"],
    ["URL, MLP", "0.971 ± 0.001", "0.614 ± 0.014", "0.888"],
    ["Image, small CNN from scratch (1 seed)", "0.939", "0.461", "0.830"],
    ["Image, frozen ResNet18 + MLP", "0.954 ± 0.001", "0.540 ± 0.069", "0.870"],
    ["Image, frozen DeiT-tiny + MLP", "0.943 ± 0.001", "0.435 ± 0.021", "0.848"],
    ["Image, MobileNetV3 fine-tuned, top half", "0.952 ± 0.003", "0.538 ± 0.026", "0.865"],
    ["Image, MobileNetV3 fine-tuned, full page", "0.967 ± 0.003", "0.565 ± 0.038", "0.888"],
    ["Early fusion (fine-tuned MobileNetV3 emb.)", "0.977 ± 0.002", "0.743 ± 0.055", "0.914"],
    ["Early fusion (frozen ResNet18 emb.)", "0.987 ± 0.002", "0.787 ± 0.011", "0.933"],
    ["Late fusion", "0.989 ± 0.001", "0.814 ± 0.031", "0.933"],
], "Table 3. Validation results (mean ± std over 3 seeds).", widths=[7.2, 3, 3, 2], bold_rows=(7, 10))
table(["Model (Phish360 test, n = 1,590)", "ROC-AUC [95% CI]", "TPR@1%FPR [95% CI]", "Prec.", "Rec.", "F1"], [
    ["Trivial statistics (floor)", "0.853 [0.832, 0.874]", "0.190 [0.046, 0.312]", "0.820", "0.684", "0.746"],
    ["URL only (LightGBM)", "0.961 [0.952, 0.969]", "0.587 [0.499, 0.661]", "0.878", "0.834", "0.855"],
    ["URL only, artifact features removed", "0.932 [0.918, 0.945]", "0.568 [0.469, 0.642]", "0.882", "0.782", "0.829"],
    ["Image only (MobileNetV3)", "0.967 [0.959, 0.974]", "0.472 [0.340, 0.601]", "0.922", "0.866", "0.892"],
    ["Early fusion (frozen ResNet18)", "0.983 [0.977, 0.988]", "0.705 [0.604, 0.796]", "0.926", "0.931", "0.929"],
    ["Late fusion", "0.984 [0.978, 0.989]", "0.770 [0.682, 0.861]", "0.957", "0.904", "0.929"],
    ["Late fusion, artifact URL features removed", "0.977 [0.968, 0.983]", "0.726 [0.651, 0.808]", "0.949", "0.893", "0.920"],
], "Table 4. Final one-time test results.", widths=[5.2, 3.4, 3.4, 1.3, 1.3, 1.3], size=9, bold_rows=(5,))
para("body",
     "**Answer to RQ1. **The screenshot model and the URL model are statistically indistinguishable in ROC-AUC "
     "(their confidence intervals overlap), but the URL model is better at the strict 1%-FPR operating point. "
     "Fusion clearly helps: both fused models beat both single modalities, and late fusion catches 77% of phishing "
     "at 1% FPR, because the two modalities make different mistakes. Three caveats apply. (i) The strongest URL "
     "feature, has_www (26% of LightGBM gain), reflects how legitimate URLs were collected; removing it with TLD and "
     "path features costs the URL model 0.03 AUC, but fusion keeps 0.977. (ii) Early fusion works better on frozen "
     "embeddings, because the fine-tuned network partly memorised its training images. (iii) When the screenshot is "
     "blank, late fusion falls back to the URL (0.970), while early fusion drops to 0.918, below URL-only.")
figure("results/phase4/ablation.png", "Figure 2. Fusion ablation on the validation split.", 14)

para("h2", "6.2 RQ2: Across Datasets and Time")
table(["Train", "Test", "ROC-AUC [95% CI]", "TPR@1%FPR"], [
    ["Phish360", "Phish360 (in-distribution)", "0.967 [0.959, 0.974]", "0.472"],
    ["Phish360", "Phish-IRIS", "**0.931** [0.909, 0.953]", "0.250"],
    ["Phish-IRIS", "Phish-IRIS (in-distribution)", "0.959 [0.941, 0.975]", "0.284"],
    ["Phish-IRIS", "Phish360", "**0.910** [0.896, 0.921]", "0.267"],
], "Table 5. Cross-dataset results for the image model (shared near-duplicates removed).", widths=[3, 5, 4.5, 2.5])
para("body",
     "**Answer to RQ2. **Both directions lose about 0.03-0.06 ROC-AUC. The ranking largely survives, but "
     "strict-threshold detection roughly halves (0.47 to 0.25 for the Phish360 model). Keeping the shared "
     "near-duplicates barely changes the numbers (0.933 and 0.912), so transfer is not explained by memorised kits. "
     "The shift mixes time with label definition, and a within-Phish360 cross-time test was not possible because "
     "the dataset has no per-sample dates.")

para("h2", "6.3 RQ3: Across Languages")
para("body",
     "Page language was detected offline from the visible HTML text (65% of legitimate and 69% of phishing pages "
     "are English). Models were trained on English pages only:")
table(["Model (English-only training)", "English test (n = 1,062)", "Non-English test (n = 519)"], [
    ["URL only", "0.946", "0.951"],
    ["Image only", "0.964 (TPR 0.533)", "**0.940** (TPR **0.274**)"],
    ["Late fusion", "0.980", "0.978"],
], "Table 6. Cross-language ROC-AUC (TPR@1%FPR in brackets for the image model).", widths=[5.5, 5, 5])
para("body",
     "**Answer to RQ3. **The screenshot model degrades on non-English pages: ROC-AUC drops by 0.024 and TPR@1%FPR "
     "halves. The URL model does not degrade, since URL statistics are largely language-neutral, and fusion is "
     "stable. Training on all languages brings the image model back to 0.962 on non-English pages.")
figure("results/phase5/generalization.png", "Figure 3. Generalization across datasets and languages.", 15)

para("h2", "6.4 RQ5 (Stretch): Brand Identification")
para("body",
     "On Phish-IRIS, a fine-tuned MobileNetV3 over 15 classes reaches test accuracy **0.872 ± 0.008** and macro-F1 "
     "**0.802 ± 0.026**, and names the correct brand on 86% of phishing pages. Apple is the weakest brand (52%, "
     "often taken for \"other\"). With three brands (adobe, alibaba, microsoft) held out of training, a max-softmax "
     "threshold separates unseen brands from known ones with **AUROC 0.828 ± 0.013**: better than chance but not "
     "reliable. The planned brand-vs-domain check was skipped because Phish-IRIS has no URLs.")
spacer()

para("h1", "7. Explainability and Robustness (RQ4)")
para("dot",
     "**Shortcut-hard pages: **On the 288 test pages where the trivial-statistics model is wrong (busy phishing "
     "pages and sparse legitimate pages), the image model falls from 0.967 to **0.809** [0.758, 0.859], the URL "
     "model to 0.927, and late fusion to 0.907.")
para("dot",
     "**Where the model looks: **Grad-CAM puts less weight on the header and logo region of phishing pages than an "
     "even spread would (0.122 of the heatmap mass vs 0.196) and more on the bottom fifth (0.252 vs 0.202). "
     "Occlusion agrees. A classifier that sees only the 20-pixel border reaches ROC-AUC 0.914, the same as one that "
     "sees only the centre (0.911), against 0.942 for the full page. The signal is global page style and density, "
     "not a local brand cue.")
para("dot",
     "**Errors: **The most confident false positives are all legitimate login or form pages; the most confident "
     "false negatives are phishing pages that clone a full, busy homepage. At threshold 0.5 the image model makes "
     "41 false positives and 75 false negatives; late fusion makes 25 and 51.")
para("dot",
     "**Robustness: **The model is robust to JPEG re-compression (quality 10: 0.960) and grayscale (0.961), but "
     "fragile to heavy blur (0.793), strong brightening (0.877) and losing the lower page (top 20% only: 0.736). "
     "Late fusion stays at 0.953 or above under every perturbation.")
figure("results/phase7/gradcam_mean.png", "Figure 4. Mean Grad-CAM heatmap by true class (test set).", 12)
figure("results/phase7/robustness.png", "Figure 5. Accuracy (top) and TPR@1%FPR (bottom) under six image perturbations; orange = image only, blue = late fusion.", 16)
para("body",
     "**Answer to RQ4. **Several independent signals point the same way: the trivial-feature floor, the "
     "shortcut-hard drop, Grad-CAM, occlusion, the border test and the error analysis. The Phish360 screenshot model "
     "largely detects a \"sparse login-style page\" rather than \"imitation of a brand\". This comes from how the "
     "dataset's legitimate class was assembled; a deployable detector would need legitimate login pages in its "
     "training and test data.")
spacer()

para("h1", "8. Demo")
para("body",
     "A static web page runs the screenshot model in the browser with onnxruntime-web. The image never leaves the "
     "device, and the page's Content-Security-Policy blocks external requests. The browser preprocessing is a "
     "line-by-line port of Pillow's Lanczos resampling and is bit-identical to the training pipeline on 23 test "
     "images. Int8 quantisation was rejected because validation ROC-AUC fell from 0.964 to 0.633. The page states "
     "that it is a research prototype. It is deployed at https://yousuf-fahim.github.io/visual-phishing-detection/.")
para("body",
     "As a small live check we captured 11 genuine web pages. Five content-rich pages (Wikipedia in English and "
     "Bengali, BBC News, python.org, the BUBT homepage) score 0.000, while all five genuine login pages (GitHub, "
     "Google, Microsoft, PayPal, Facebook) score between 0.976 and 0.9995. This is the shortcut of Section 7 seen "
     "outside the dataset: the model flags \"login page\", not \"phishing\". It is an illustration on 11 pages, not "
     "an evaluation.")
spacer()

para("h1", "9. Limitations & Future Works")
para("h2", "Limitations:")
for t in [
    "**Dataset bias and label noise: **Phish360's legitimate class is mostly homepages and its phishing class mostly login pages. Our image results are inflated by this confound, which we measured but could not remove.",
    "**Phish-IRIS label mapping: **\"other\" is assumed legitimate; the mirror misses 3 images and carries a strong format shortcut (trivial-feature AUC 0.995) that cropping only partly removes.",
    "**Collection periods: **No per-sample dates were available, so cross-time effects are confounded with dataset differences.",
    "**Language detection **is statistical and can be wrong; most non-English languages had too few test pages for separate conclusions.",
    "**No adversarial evaluation: **an attacker could probably evade the model by padding a phishing page with homepage-like content.",
    "**Compute: **CPU-only training limited us to small backbones, at most 15 epochs, and frozen larger models.",
]:
    para("bullet", t)
para("h2", "Future Works:")
for t in [
    "**Better benchmark: **add legitimate login pages to training and test data so the login-page shortcut cannot work.",
    "**Adversarial robustness: **test the models against deliberate visual evasion.",
    "**Brand-domain consistency: **combine brand identification with domain checks on a dataset that has URLs.",
    "**Text-aware features: **add OCR-extracted multilingual text to the image model.",
]:
    para("bullet", t)
spacer()

para("h1", "10. Ethics")
para("body",
     "We used only the downloaded datasets, under their terms (Phish-IRIS is for academic use), and cite both. No "
     "live phishing URL was visited, fetched or rendered. URLs and HTML were treated as untrusted strings, and HTML "
     "was parsed only as text with scripts removed. Raw screenshots, URLs and HTML are not committed or published, "
     "only aggregate figures. No phishing screenshot appears in the demo, and nothing in this report describes how "
     "to build a phishing page.")
spacer()

para("h1", "11. Conclusion")
para("body",
     "A fine-tuned MobileNetV3 detects Phish360 phishing screenshots with ROC-AUC 0.967, on par with URL features, "
     "and fusing the two gives 0.984 with 77% detection at 1% false positives. But much of the screenshot model's "
     "skill comes from a dataset shortcut: it separates sparse login pages from busy homepages. Its performance "
     "falls to 0.809 where that shortcut fails, and it loses about half its strict-threshold detection rate on "
     "another dataset or on non-English pages. Screenshots are a useful complementary signal, best combined with URL "
     "features. Benchmarks for visual phishing detection should include legitimate login pages and report shortcut "
     "baselines and shifted test sets alongside in-distribution accuracy.")
spacer()

para("h1", "12. Development Team")
table(["ID", "Name", "Primary Contribution"], [
    ["22235103226", "Yousuf Sharif Fahim", "Setup and Model Training"],
    ["22235103069", "Nusrat Jahan Tanha", "Model Execution and Reports"],
], "Table 7. Team members and contributions.", widths=[4.5, 5.5, 6], size=11)
para("body",
     "All code, results and the demo are in the project repository "
     "(github.com/yousuf-fahim/visual-phishing-detection). Every number in this report is produced by a script in "
     "src/ that writes to results/, with fixed random seeds.")

page_break()
para("h1", "13. References")
for t in [
    "Almakhamreh, A. H. A., & Bozkir, A. S. (2026). CrossPhire: Benefiting multimodality for robust phishing web page identification. Applied Sciences, 16(2), 751. https://doi.org/10.3390/app16020751",
    "Bozkir, A. S., & Dalgic, F. C. (2018). Phish-IRIS dataset: A small scale multi-class phishing web page screenshots dataset. Mendeley Data, V1. https://doi.org/10.17632/tk4fkswtj5.1",
    "Dalgic, F. C., Bozkir, A. S., & Aydos, M. (2018). Phish-IRIS: A new approach for vision based brand prediction of phishing web pages via compact visual descriptors. ISMSIT 2018. arXiv:1905.07767",
    "Hacettepe University. (n.d.). Phish360: A multimodal dataset for phishing detection. Retrieved from https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/",
    "Abdelnabi, S., Krombholz, K., & Fritz, M. (2020). VisualPhishNet: Zero-day phishing website detection by visual similarity. Proceedings of the ACM Conference on Computer and Communications Security (CCS).",
    "Lin, Y., Liu, R., Divakaran, D. M., et al. (2021). Phishpedia: A hybrid deep learning based approach to visually identify phishing webpages. USENIX Security Symposium.",
    "Liu, R., Lin, Y., Yang, X., Ng, S. H., Divakaran, D. M., & Dong, J. S. (2022). Inferring phishing intention via webpage appearance and dynamics: A deep vision based approach. USENIX Security Symposium.",
    "Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence, 2, 665-673.",
    "Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. IEEE International Conference on Computer Vision (ICCV).",
    "Howard, A., et al. (2019). Searching for MobileNetV3. IEEE/CVF International Conference on Computer Vision (ICCV).",
    "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).",
    "Touvron, H., et al. (2021). Training data-efficient image transformers & distillation through attention. International Conference on Machine Learning (ICML).",
    "Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems (NeurIPS), 30.",
]:
    para("ref", t)

d.save(str(OUT))
print("saved", OUT)
