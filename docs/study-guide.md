# Master Study Guide: Visual Phishing Detection

**For:** the CSE478 presentation and viva. **Read in this order:** Part 1 (the story), Part 2 (slide guide), then Parts 3–6 as needed. Part 7 is the question bank; practise it out loud.

Every number here comes from the project's `results/` files. If you only remember one table, make it the one in Part 6.

---

## Part 1. The story in 60 seconds

> We asked whether a neural network can detect phishing websites from a screenshot alone. We trained a small CNN from scratch, fine-tuned a pretrained MobileNetV3, and used frozen ResNet18 and a small Vision Transformer, then compared them with a URL-feature model and with fusing both. On a leakage-free test set the screenshot CNN reaches ROC-AUC 0.967, the URL model 0.961, and combining them 0.984, catching 77% of phishing when only 1 in 100 legitimate pages may be flagged.
>
> But we also found that the CNN partly takes a shortcut. In this dataset legitimate pages are busy homepages and phishing pages are sparse login forms, so file size alone already gives 0.853. Where that shortcut points the wrong way, the CNN drops to 0.809, and Grad-CAM shows it looks at the empty space below forms, not at logos. Real login pages of GitHub, Google, PayPal and others all score about 98–100% "phishing". It also weakens on another dataset (0.91–0.93) and on non-English pages (0.940). So screenshots are a useful complement to URLs, not a standalone detector.

**Your three key messages:**
1. Fusion works: 0.984, 77% caught at 1% false alarms.
2. The CNN partly learned a shortcut ("sparse login page = phishing").
3. We measured this honestly: leakage-free splits, a shortcut floor, test set used once, 3 seeds, confidence intervals.

### Honest reality check (know your weak spots before the teacher finds them)

| Weak spot | What to say |
|---|---|
| "You didn't design a new network." | Correct. The goal was a careful study: transfer learning, generalization and explainability. A new architecture was not a research question. We did train a CNN from scratch as a baseline (0.939). |
| "The image model doesn't beat the URL model." | That is a finding, not a failure. They are statistically tied in ROC-AUC (confidence intervals overlap), and they make different mistakes, which is why fusion reaches 0.984. |
| "LightGBM isn't a neural network." | It's the non-neural baseline, and we also trained a URL MLP (0.971 validation), which ties LightGBM. The neural parts are the CNNs, the ViT, the MLPs and the fusion network. |
| "Your model is just learning page density." | Partly yes, and we proved it ourselves (shortcut floor, shortcut-hard subset, Grad-CAM, live login-page test). Finding that is the most valuable part of the project. |
| "Only CPU, small models, 15 epochs." | Hardware limit, handled deliberately: frozen backbones for big models, early stopping, documented in the plan. |
| "Phish-IRIS results look perfect elsewhere." | Simple statistics reach 0.995 on it, so high scores there mean little. We cropped images to remove the shape cue and say the JPEG cue remains. |

---

## Part 2. Slide-by-slide guide (key points, not a script)

The deck follows the standard research flow: **01 Introduction, 02 Motivation, 03 Problem Statement, 04 Research Objectives, 05 Literature Review, 06 Proposed Method, 07 Results, 08 Conclusion, 09 References.** 15 main slides (about 10 minutes), then a "Backup slides" divider (16) and four backups (17–20). The timed version is in `presentation-script.pdf`.

**1. Title.** Introduce yourself and your teammate, Nusrat Jahan Tanha. One line: we detect phishing pages from screenshots with neural networks, and check what the network really learns.

**2. Outline.** Nine sections, the usual research flow. Under 20 seconds.

**3. 01 Introduction.** Screenshot models (CNN from scratch, MobileNetV3 fine-tuned, frozen ResNet18 and a ViT), a URL model with fusion, and a browser demo. Built carefully: leak-free splits, 3 seeds, test set used once.

**4. 02 Motivation.** **Addresses are cheap to change; the look must match the brand.** Fake designs are reused for years (97 identical designs across the 2018 and 2020–23 datasets). People judge a site by its look.

**5. 03 Problem Statement.** Papers report 98–99%, but: **leaky test sets** (15.5% of the official test pages have a copy in training), **shortcuts** (file size and colour alone give 0.85), and **untested generalization**.

**6. 04 Research Objectives.** Fair benchmark; compare and fuse models; test generalization; explain the model and ship a demo.

**7. 05 Literature Review.** Phish-IRIS 2018 (colour/edge descriptors + SVM/RF), VisualPhishNet 2020 (learned visual similarity), Phishpedia 2021 (logo + domain check), CrossPhire 2026 (URL + HTML + screenshot; released Phish360). **Gap:** in-distribution accuracy only; leakage, shortcuts, languages and explanations rarely checked. Our contribution is the evaluation, not a new architecture.

**8. 06 Proposed Method, Data.** Fingerprint (≤ 6 of 64 bits apart = copy) + same site → groups → 70/15/15 split, **0 groups cross.** 168 blank screenshots removed (155 phishing). Shortcut floor 0.85.

**9. 06 Proposed Method, Models.** Letterbox to 224×224, light augmentation, **no flips**. CNN from scratch, **MobileNetV3 fine-tuned (main; 0.967 vs 0.939 from scratch)**, ResNet18 and ViT frozen. URL: 29 features, LightGBM and an MLP. Fusion: early (one network) and late (average).

**10. 07 Results, Accuracy.** Screenshot 0.967 ≈ URL 0.961. **Late fusion 0.984, catches 77%** (vs 59% and 47%) at 1 false alarm per 100 legit pages. Different mistakes.

**11. 07 Results, Explainability.** Grad-CAM: attention below the form, not on the logo. **Real login pages score 98–100% phishing**; homepage clones missed; **0.967 → 0.809** where the shortcut fails. Optional live demo here.

**12. 07 Results, Generalization.** Another dataset 0.93 / 0.91; other languages 0.964 → 0.940; strict detection roughly halves. URL model holds; fusion 0.978. No dates → no time split.

**13. 08 Conclusion.** Fusion works; the CNN partly learned a shortcut; it weakens on new data. Next: legit login pages in training, evasion tests, dated data, GPU.

**14. 09 References.** Point, don't read.

**15. Thank you.** Invite questions.

**Backups:** 17 full results table, 18 robustness, 19 brand identification, 20 training setup. Slide 16 is only the divider.

**Demo checklist (night before):** open the demo link and the `test-images` folder; test that dragging works on the presentation laptop; keep `07_login_github.png` and `01_wikipedia_neural_network.png` ready. If Wi-Fi fails, skip the live demo and use slide 11.

---

## Part 3. What we did, phase by phase (what, why, numbers)

### Phase 0. Environment
Python 3.13, PyTorch 2.15 (CPU), timm, scikit-learn, LightGBM, pinned in `requirements.txt`. **No GPU** (Ryzen 5 7500F, 6 cores), which shaped later choices. **Why pin versions:** results must be reproducible; library updates can change defaults.

### Phase 1. Data audit, leakage, shortcuts, splits
- **Index:** 10,748 Phish360 samples (6,416 legit, 4,332 phishing, 46 brands); 2,849 Phish-IRIS images (1,397 "other" = legit, 1,452 brand pages = phishing). 0 corrupt images; 10 missing HTML files.
- **Labels:** from folder names (`L…_legitimate`, `P…_<brand>`), because 86 `label.txt` files were empty and 8 had nonsense values.
- **Near-duplicates:** perceptual hash (pHash) of every screenshot; pairs within Hamming distance 6 of 64 bits linked; same registered domain linked; union-find builds **leakage groups.**
- **Official split leakage:** 429 of 2,771 official test samples (15.5%) share a group with training (80 near-duplicate screenshots, 356 same domain).
- **Splits:** StratifiedGroupKFold into 20 folds; folds 0–2 = test (15%), 3–5 = validation (15%), rest = train (70%). Stratified = same phishing share in each split (~39.7%). **0 groups cross.** Phish360: 7,451 / 1,591 / 1,590 pages.
- **Exclusions:** 168 near-blank screenshots (white fraction > 0.97 or grey std < 5); 155 of them phishing (failed or taken-down pages).
- **Shortcut check:** LightGBM on 10 trivial features (width, height, aspect, file size, mean R/G/B, white fraction, grey std, JPEG flag), grouped 5-fold CV: **Phish360 0.850**, **Phish-IRIS 0.995**. Single feature: file size AUC 0.79 (inverted).
- **Cross-dataset copies:** 97 near-duplicate clusters shared between the datasets (208 Phish-IRIS, 247 Phish360 samples): kits reused for years. Removed from cross-dataset tests.

### Phase 2. URL baseline
- **29 lexical features** from the URL string only: lengths (URL, host, path, query), digit/special/upper ratios, subdomain count, dots, hyphens, slashes, path depth, query params, `@`, port, IP host, https, www, entropy (URL and host), suspicious words (login, verify, secure, ...), registered-domain length/digits, TLD length, file extension, root path; plus TLD as a category.
- **Models:** logistic regression (val 0.962), **LightGBM** (2,000 trees max, lr 0.03, 31 leaves, early stopping; val **0.970**, TPR@1%FPR 0.63), **MLP** (2 × 64 ReLU, dropout 0.2, Adam; val 0.971).
- **Artifacts:** top feature `has_www` (26% of gain) reflects collection (legit URLs from a top-sites list). Removing www + TLD + path-structure features: LightGBM 0.970 → **0.943**.

### Phase 3. Image models (the neural-network core)
- **Preprocessing:** Lanczos resize keeping aspect ratio, letterbox on a 224×224 canvas padded with the ImageNet mean colour (becomes 0 after normalisation). Phish-IRIS first cropped to 4:3 (else the band width leaks the aspect ratio). Variant: top half only ("above the fold").
- **Augmentation:** random crop 85–100% area, JPEG re-compression (q 50–95, p 0.3), colour jitter (0.2, hue 0.02), Gaussian blur (σ 0.1–1, p 0.3). **No horizontal flips.**
- **Small CNN from scratch:** 4 blocks of conv3×3 → BatchNorm → ReLU → MaxPool, widths 32/64/128/256, first conv stride 2, then global average pooling, dropout 0.3, one linear output. **389,153 parameters.** Val ROC-AUC **0.939**.
- **MobileNetV3-small fine-tuned** (ImageNet weights, all layers trained, 1.52M params): AdamW lr 5e-4, weight decay 0.01, cosine schedule, batch 32, ≤15 epochs, early stopping on val ROC-AUC (patience 4). Val **0.967 ± 0.003** (3 seeds), ~17 min per run. Top half only: 0.952.
- **Frozen backbones + heads:** embeddings from ResNet18 (512-d), DeiT-tiny (192-d), MobileNetV3 (1024-d); logistic regression or MLP head. Best frozen ResNet18 + MLP **0.954**.
- **Why frozen for ResNet18/DeiT:** fine-tuning on CPU would exceed 40 min per run (measured ~4 min/epoch).

### Phase 4. Fusion
- **Early fusion:** standardised image embedding concatenated with URL features → MLP (256 → 64 → 1, dropout). On fine-tuned MobileNetV3 embeddings: 0.977; on **frozen ResNet18** embeddings: **0.987**.
- **Late fusion:** average of URL and image probabilities, no weights fitted: **0.989** val, TPR@1%FPR 0.81.
- **Why frozen embeddings fused better:** the fine-tuned network partly memorised its training images, so its training embeddings look cleaner than on new pages; the fusion head over-trusts them.
- **Robustness probe:** blank screenshot → late fusion 0.970 (falls back to URL), early fusion 0.918 (below URL-only). URL missing → both ≈ image-only.

### Phase 5. Final test and generalization (test set used once)
- **Test (n = 1,590):** trivial floor 0.853; URL 0.961 [0.952, 0.969]; image 0.967 [0.959, 0.974]; early fusion 0.983; **late fusion 0.984 [0.978, 0.989]**, TPR@1%FPR 0.77.
- **Shortcut-hard subset** (288 pages the trivial model gets wrong): image **0.809**, URL 0.927, late fusion 0.907.
- **Cross-dataset:** Phish360 → Phish-IRIS 0.931; Phish-IRIS → Phish360 0.910 (in-distribution 0.967 and 0.959). TPR@1%FPR roughly halves.
- **Cross-language:** language from visible page text (langdetect). English-only image model: 0.964 English vs **0.940** non-English (TPR 0.53 → 0.27). URL model: 0.946 vs 0.951 (no drop). Late fusion: 0.980 vs 0.978.
- **Cross-time:** skipped; Phish360 has no per-sample dates.

### Phase 6. Brand identification (stretch, Phish-IRIS)
15 classes, fine-tuned MobileNetV3 with class-weighted cross-entropy: **accuracy 0.872, macro-F1 0.802.** Open set: adobe, alibaba, microsoft removed from training; max-softmax confidence flags them with **AUROC 0.828.** Apple weakest (52%).

### Phase 7. Explainability and robustness
- **Grad-CAM** (last MobileNetV3 block) over all test pages: on phishing pages only 0.122 of heat mass in the top 20% (header/logo) vs 0.196 for an even spread; 0.252 in the bottom 20% vs 0.202.
- **Occlusion** (32×32 grey patch, 7×7 grid): phishing predictions most sensitive to the lower-middle page; legit predictions barely move.
- **Border vs centre** (frozen ResNet18 + logistic regression): full page 0.942, **border ring only 0.914**, centre only 0.911 → signal is global page style, not a local cue.
- **Errors:** confident false positives = legit login/form pages; false negatives = homepage clones. Image-only at 0.5: 41 FP, 75 FN; late fusion: 25 FP, 51 FN.
- **Robustness (test ROC-AUC, clean 0.967):** JPEG q10 0.960, greyscale 0.961, blur σ4 0.793, brightness ×2 0.877, top 20% only 0.736. Late fusion ≥ 0.953 everywhere.

### Phase 8. Demo
ONNX export (matches PyTorch to 5×10⁻⁷), 6 MB fp32; int8 quantisation rejected (val AUC 0.964 → 0.633). Browser preprocessing is a JavaScript port of Pillow's Lanczos resize, **bit-identical** on 23 test images. Runs with onnxruntime-web (WebAssembly); the page's Content-Security-Policy blocks external requests. Live: yousuf-fahim.github.io/visual-phishing-detection. Live check on 11 genuine pages: content pages 0%, all 5 real login pages 97.6–99.95%.

---

## Part 4. Neural network concepts you must be able to explain

### 4.1 Basics
- **Neuron:** weighted sum of inputs plus a bias, passed through an activation: y = f(w·x + b).
- **Activation functions:** ReLU f(x) = max(0, x) (fast, avoids vanishing gradients for x > 0). Sigmoid σ(x) = 1/(1+e⁻ˣ) squashes to 0–1, used on our single output to give p(phishing). Softmax turns K scores into K probabilities (brand ID). MobileNetV3 uses **hard-swish** (a cheap approximation of swish, x·σ(x)).
- **Loss: binary cross-entropy** L = −[y log p + (1−y) log(1−p)]. We use `BCEWithLogitsLoss`, which applies the sigmoid inside the loss for numerical stability. Brand ID uses **cross-entropy** with class weights (rare brands weighted up).
- **Backpropagation:** chain rule computes the gradient of the loss with respect to every weight, layer by layer from output back to input.
- **Gradient descent:** w ← w − η·∇L. **Mini-batch** = gradient from 32 images at a time. **Epoch** = one pass over the training set.
- **Adam / AdamW:** adaptive learning rate per weight using running averages of gradients (momentum) and squared gradients. **AdamW** applies weight decay separately from the gradient update (decoupled), which regularises better than L2 inside Adam.
- **Learning rate schedule:** cosine annealing lowers the learning rate smoothly from its start value towards 0 over the epochs, so training takes big steps first and fine steps later.

### 4.2 Overfitting and regularisation
- **Overfitting:** the model memorises training data; training loss keeps falling while validation loss rises. Our MobileNetV3 curves show this after epoch 5–8 (training loss 0.06, validation loss rising).
- **Early stopping:** evaluate on validation after every epoch, keep the best checkpoint, stop after 4 epochs without improvement.
- **Dropout:** randomly zeroes activations during training (0.3 before our CNN's output layer), so the network can't rely on single units.
- **Weight decay:** penalises large weights (0.01).
- **Batch normalisation:** normalises each layer's activations per mini-batch, then rescales with learned parameters; stabilises and speeds up training. At test time it uses running averages.
- **Data augmentation:** realistic random changes (crop, colour, blur, JPEG) so the model sees more variety. **No horizontal flips**: a mirrored web page never happens and layout carries meaning (logo top-left, text left to right).

### 4.3 Convolutional neural networks
- **Convolution:** a small kernel (3×3) slides over the image computing weighted sums; each kernel detects one pattern (edge, colour blob, text stroke) and produces a feature map. Weights are shared across positions, so far fewer parameters than a dense layer, plus translation equivariance.
- **Stride:** step size of the kernel; stride 2 halves width and height. **Padding:** adds a border so the output keeps its size.
- **Pooling:** max pooling 2×2 keeps the strongest response in each 2×2 window, halving the size and adding small-shift invariance.
- **Receptive field:** the region of the input one unit "sees"; it grows with depth, so deep layers see large structures like whole forms.
- **Global average pooling:** averages each final feature map to one number → a fixed-length vector regardless of image size.
- **Our small CNN, shapes:** input 3×224×224 → conv s2 + pool → 32×56×56 → 64×28×28 → 128×14×14 → 256×7×7 → GAP → 256 → dropout → linear → 1 logit.
- **Parameter count (be ready to compute):** conv weights = in × out × 3 × 3 (no bias, because BatchNorm follows). 3·32·9 = 864; 32·64·9 = 18,432; 64·128·9 = 73,728; 128·256·9 = 294,912. BatchNorm 2 per channel: 64 + 128 + 256 + 512. Linear 256 + 1. **Total 389,153.**

### 4.4 Transfer learning
- A network trained on ImageNet (1.2M photos, 1,000 classes) has learned general visual features. **Fine-tuning:** start from those weights, replace the last layer with our 1-output layer, train all layers with a small learning rate (5e-4). **Frozen backbone (feature extraction):** keep the pretrained weights fixed, extract the vector before the classifier (embedding), train only a small head. Frozen is ~300× faster on CPU but slightly less accurate (0.954 vs 0.967).
- **Why it helps:** with only ~7,500 training screenshots, learning low-level features from scratch is data-hungry; pretrained features transfer even from photos to screenshots.
- **ImageNet normalisation:** subtract mean (0.485, 0.456, 0.406) and divide by std (0.229, 0.224, 0.225) per channel, because the pretrained weights expect inputs on that scale.

### 4.5 The architectures we used
- **MobileNetV3-small (main model, 1.52M params):** designed for phones. Uses **depthwise separable convolutions** (a per-channel 3×3 conv followed by a 1×1 conv that mixes channels: far fewer multiplications than a normal conv), **inverted residual blocks** (expand channels, depthwise conv, project back, with a skip connection), **squeeze-and-excitation** (learns a weight per channel from global context, so useful channels are emphasised), and **hard-swish** activations. Architecture found with neural architecture search. Ideal for CPU training and browser deployment.
- **ResNet18 (11.2M params):** **residual connections** add the block's input to its output (y = F(x) + x), so gradients flow through deep networks and each block learns a correction. 512-d embedding.
- **DeiT-tiny (Vision Transformer, 5.5M params):** splits the image into 16×16 patches, embeds each as a token, adds position embeddings, and runs **self-attention** layers where every patch can attend to every other patch (global context from the first layer). DeiT = trained data-efficiently on ImageNet with distillation. 192-d embedding. It did worst frozen (0.943), plausibly because ViTs need more data or fine-tuning to adapt.
- **MLP:** fully connected layers with ReLU; used for URL features (2×64) and as heads/fusion networks.
- **LightGBM (not neural):** gradient-boosted decision trees: each new tree fits the errors of the previous ones. Strong on tabular data; used as the URL baseline.

### 4.6 Fusion
- **Early (feature-level):** concatenate the image embedding and URL feature vector, train one network on both. Can learn interactions but is fragile when one input is missing.
- **Late (decision-level):** train separately, average the probabilities. Nothing to overfit, degrades gracefully.

### 4.7 Explainability
- **Grad-CAM:** take the gradient of the predicted class score with respect to the last convolutional feature maps, average it over each map to get one weight per channel, take the weighted sum of the maps, apply ReLU, upsample to the image. Bright = regions that increased the score. Coarse (7×7 here).
- **Occlusion:** cover one patch with grey, re-score, record the change in probability; repeat over a grid. Model-agnostic and direct, but misses evidence spread redundantly over the page.
- **Shortcut learning:** a network solves the training task through the easiest signal that separates the labels, which may not be the intended cause (here: page density instead of brand imitation).

### 4.8 Open-set recognition (brand ID)
A normal softmax classifier must choose one known class even for an unknown brand. **Max-softmax thresholding:** low top-class probability → "unknown". Our AUROC 0.828: better than chance, not reliable; softmax networks are often over-confident on unfamiliar inputs.

### 4.9 Deployment
- **ONNX:** a standard file format for neural networks, runnable outside PyTorch (here in the browser via WebAssembly).
- **Quantisation:** storing weights as 8-bit integers instead of 32-bit floats (4× smaller, faster). Dynamic int8 destroyed our accuracy (0.964 → 0.633); MobileNetV3's hard-swish and squeeze-excite layers are known to be sensitive. We kept fp32 (6 MB).
- **Train/serve skew:** if deployment preprocesses inputs differently from training, predictions silently change. We ported Pillow's resize to JavaScript and verified bit-identical output.

---

## Part 5. Evaluation and data concepts

- **Data leakage:** information from the test set reaching training (e.g. a copy of a test page in training), inflating scores. Fixed by grouped splits.
- **Perceptual hash (pHash):** resize to 32×32 greyscale, take the discrete cosine transform, keep the low-frequency 8×8 block, set each bit to 1 if above the median → 64-bit fingerprint robust to small changes. Hamming distance = number of differing bits.
- **Stratified split:** each split keeps the same class ratio. **Grouped split:** all members of a group in one split.
- **Train / validation / test:** train fits weights; validation chooses models, epochs and settings; test is opened **once** at the end for an honest estimate.
- **Confusion matrix:** TP (phishing caught), FP (legit flagged), TN, FN (phishing missed).
- **Precision** = TP/(TP+FP): of flagged pages, how many were phishing. **Recall (TPR)** = TP/(TP+FN): of phishing pages, how many we caught. **F1** = harmonic mean of the two.
- **ROC curve:** TPR vs FPR (= FP/(FP+TN)) across all thresholds. **ROC-AUC:** area under it = probability a random phishing page scores higher than a random legit page. 0.5 = guessing, 1.0 = perfect ranking. Threshold-free and robust to class imbalance.
- **TPR @ 1% FPR:** recall at the threshold where only 1% of legit pages are flagged. The operating point a real deployment needs, because false alarms on legit sites are costly. Much stricter than AUC (0.967 AUC but only 47% caught).
- **Why not accuracy:** with 40% phishing, accuracy hides the trade-off between false alarms and misses.
- **Bootstrap 95% CI:** resample the test set with replacement 1,000 times, recompute the metric each time (averaged over seeds), take the 2.5th and 97.5th percentiles. Overlapping intervals → no reliable difference.
- **Seeds:** randomness in initialisation, shuffling and augmentation; we run seeds 42/43/44 and report mean ± std.

---

## Part 6. Numbers cheat sheet

| What | Value |
|---|---|
| Phish360 samples / legit / phishing / brands | 10,748 / 6,416 / 4,332 / 46 |
| Phish-IRIS images | 2,849 (14 brands + other) |
| Official split leak | 15.5% of test (429 / 2,771) |
| Splits (Phish360, after exclusions) | 7,451 / 1,591 / 1,590 |
| Blank screenshots removed | 168 (155 phishing) |
| Trivial-feature floor (CV) | Phish360 0.850, Phish-IRIS 0.995 |
| Trivial floor on test | 0.853 |
| Small CNN from scratch (val) | 0.939, 389,153 params |
| Frozen ResNet18 / DeiT-tiny + MLP (val) | 0.954 / 0.943 |
| MobileNetV3 fine-tuned (val) | 0.967 ± 0.003 (top half: 0.952) |
| URL LightGBM / MLP / LR (val) | 0.970 / 0.971 / 0.962 |
| URL without artifact features (val) | 0.943 |
| Late fusion (val) | 0.989, TPR@1%FPR 0.81 |
| **Test: URL / image / early / late fusion** | **0.961 / 0.967 / 0.983 / 0.984** |
| **Test TPR@1%FPR: URL / image / late** | **59% / 47% / 77%** |
| Shortcut-hard (n = 288): image / URL / late | 0.809 / 0.927 / 0.907 |
| Cross-dataset (image) | 0.931 (→ IRIS), 0.910 (→ Phish360) |
| English-trained image: English / non-English | 0.964 / 0.940 |
| Brand ID accuracy / macro-F1 / unknown AUROC | 0.872 / 0.802 / 0.828 |
| Border-only / centre-only / full (frozen ResNet18) | 0.914 / 0.911 / 0.942 |
| Robustness: JPEG q10 / grey / blur σ4 / top 20% | 0.960 / 0.961 / 0.793 / 0.736 |
| Errors at 0.5: image FP/FN, late fusion FP/FN | 41/75, 25/51 |
| Live check: real login pages | 97.6–99.95% "phishing" |
| ONNX size; int8 AUC | 6 MB; 0.633 (rejected) |

---

## Part 7. Question bank (practise out loud)

### A. Motivation and scope
1. **Why screenshots?** The URL is cheap to change; the visual appearance must imitate the brand to fool users, so it's a harder-to-fake signal in principle.
2. **What is your contribution?** A careful evaluation: leakage-free splits, a shortcut baseline, generalization across datasets and languages, and explainability that reveals what the CNN relies on. Not a new architecture; Phish360's authors already published a multimodal detector (CrossPhire).
3. **Why is this a neural network project if your best single model ties LightGBM?** All image models are neural networks (CNN from scratch, MobileNetV3, ResNet18, ViT), as are the URL MLP and the fusion network. LightGBM is the comparison baseline, and the URL MLP ties it anyway.
4. **Is this usable as a security product?** No, and the demo says so. It's a research prototype; the live check shows it flags genuine login pages.

### B. Data and leakage
5. **What is data leakage here?** Copies of the same phishing page in train and test let the model "recognise" rather than "detect" — inflated scores.
6. **How did you detect copies?** Perceptual hash with Hamming distance ≤ 6 of 64 bits, plus same registered domain.
7. **Why 6 bits?** About 10% of bits; a common pHash near-duplicate threshold that catches re-renders and small edits but not different pages.
8. **Why not use the official split?** 15.5% of its test pages have a copy or same-domain page in training.
9. **How were splits made?** StratifiedGroupKFold, 20 folds, 3 folds test, 3 validation, 14 train (70/15/15), seed 42; zero groups cross.
10. **Why remove blank screenshots?** 168 blank pages, 155 phishing (taken-down sites). The model would learn "blank = phishing", which says nothing about phishing visuals.
11. **How are labels defined?** Phish360: folder name (legitimate vs brand). Phish-IRIS: 14 brand folders = phishing, "other" = legitimate, following the authors' description.
12. **Class balance?** ~40% phishing in Phish360 splits, ~50% in Phish-IRIS; same in each split (stratified).

### C. Shortcuts
13. **What is the shortcut floor?** A LightGBM on trivial statistics (no neural network): 0.853 on Phish360 test. Any real model must beat it clearly.
14. **Why do simple statistics work?** Legitimate pages are busy homepages (bigger PNG files, less white); phishing pages are sparse login forms.
15. **Why is Phish-IRIS 0.995?** Most "other" images are square 1024×1024 JPEGs; phishing images are wide PNGs. Shape and file format give the label away.
16. **How did you handle it?** Cropped Phish-IRIS images to the 4:3 shape before letterboxing so band width can't leak shape. The JPEG artefacts remain; we state that.
17. **What is the shortcut-hard subset?** The 288 test pages the trivial model gets wrong: busy phishing pages and sparse legit pages. The CNN drops to 0.809 there.

### D. Preprocessing and augmentation
18. **Why 224×224?** Standard ImageNet input size for pretrained backbones, and fast on CPU.
19. **What is letterboxing and why?** Resize keeping aspect ratio and pad to a square. Stretching would distort pages differently depending on size, which the model could learn.
20. **Why pad with grey?** The ImageNet mean colour becomes exactly 0 after normalisation, so padding carries no signal.
21. **Why no horizontal flips?** Mirrored web pages don't exist; layout (logo position, reading direction) is meaningful.
22. **Why JPEG and blur augmentation?** Screenshots in practice get compressed and resized; makes the model robust (JPEG q10 still 0.960).
23. **Why ImageNet normalisation?** Pretrained weights expect inputs with that mean and std.

### E. Architecture and training
24. **Describe your scratch CNN.** Four conv-BN-ReLU-maxpool blocks (32, 64, 128, 256 channels), first conv stride 2, global average pooling, dropout 0.3, one output. 389k params.
25. **Why use BatchNorm without conv bias?** BatchNorm subtracts the mean, cancelling any bias; its own shift parameter replaces it.
26. **Why did MobileNetV3 beat the scratch CNN?** Pretrained ImageNet features; with ~7,500 images learning from scratch is data-limited.
27. **Explain depthwise separable convolution.** A 3×3 conv per channel (spatial filtering) followed by a 1×1 conv across channels (mixing). Roughly 8–9× fewer multiplications than a normal 3×3 conv.
28. **What is squeeze-and-excitation?** Global-average-pool each channel, pass through a tiny 2-layer network, output a 0–1 weight per channel, rescale channels. Lets the network emphasise informative channels.
29. **What is a residual connection?** Output = F(x) + x. Gradients flow through the identity path, enabling deep networks.
30. **How does a Vision Transformer differ from a CNN?** It splits the image into patches and uses self-attention, so every patch can relate to every other patch from the first layer; CNNs build global context gradually through local convolutions. ViTs have weaker built-in assumptions, so they usually need more data.
31. **Fine-tuning vs feature extraction?** Fine-tuning updates all weights (better fit, slower, risk of overfitting); feature extraction freezes the backbone and trains a head (fast, less accurate).
32. **Loss function?** Binary cross-entropy with logits (sigmoid inside for stability). Brand ID: class-weighted cross-entropy.
33. **Optimizer and learning rate?** AdamW, lr 1e-3 (scratch) and 5e-4 (pretrained, smaller to avoid destroying pretrained features), weight decay 0.01, cosine annealing.
34. **Batch size, epochs?** 32; up to 15 epochs; early stopping patience 4 on validation ROC-AUC.
35. **How did you detect overfitting?** Learning curves: training loss fell to 0.06 while validation loss rose after epoch 5–8.
36. **Why 3 seeds?** Results vary with random initialisation and data order; mean ± std shows the variation (MobileNetV3 0.967 ± 0.003).
37. **How long did training take?** About 16–19 minutes per MobileNetV3 run on CPU; frozen heads a few seconds.
38. **Why AdamW and not SGD?** Faster, less tuning for small budgets; decoupled weight decay regularises properly.
39. **What does the sigmoid output mean?** p(phishing) between 0 and 1; threshold 0.5 for precision/recall, all thresholds for ROC-AUC.

### F. Results
40. **Which model is best?** Late fusion: test ROC-AUC 0.984, 77% caught at 1% FPR.
41. **Is the screenshot better than the URL?** Not reliably: 0.967 vs 0.961 with overlapping 95% intervals. URL is better at the strict 1% FPR point (59% vs 47%).
42. **Why does fusion help?** The two models make different mistakes; averaging corrects errors one model makes and the other doesn't.
43. **Why did late fusion beat early fusion?** Early fusion over-trusted the fine-tuned embeddings (memorised training images); averaging has nothing to overfit.
44. **What happens if the screenshot is blank?** Late fusion falls back to the URL (0.970); early fusion drops to 0.918.
45. **Why is TPR@1%FPR so much lower than AUC?** AUC averages over all thresholds; at the strict threshold real systems need, only 47% of phishing is caught by the image model.
46. **Did you tune on the test set?** No. Every choice was made on validation; the test set was used once.
47. **What does the confidence interval tell you?** How much the score could move with a different test sample; overlapping intervals mean no reliable difference.

### G. Explainability
48. **What is Grad-CAM?** Gradient-weighted class activation mapping: weights the last conv feature maps by the gradient of the class score, giving a coarse heatmap of evidence.
49. **What did Grad-CAM show?** On phishing pages, heat below the form and in the footer, less than average on the header/logo.
50. **Why use occlusion as well?** It's direct (change the input, watch the output) and model-agnostic, confirming Grad-CAM.
51. **What does the border-only result mean?** A 20-pixel frame alone gives 0.914, about equal to the centre (0.911): the model uses global page style and density, not a specific local object like a logo.
52. **What are typical errors?** False positives: genuine login pages. False negatives: phishing clones of full homepages.
53. **Is Grad-CAM proof?** No, it's approximate. But several independent signals agree: shortcut floor, shortcut-hard drop, occlusion, border test, error analysis, live check.

### H. Generalization
54. **What is distribution shift?** Test data that differs from training data (other dataset, era, language).
55. **Cross-dataset results?** 0.931 and 0.910; ranking survives but strict detection halves.
56. **Why does performance drop?** Different collection periods, kits and rendering, and different label definitions (homepages vs "other" pages).
57. **Did you remove shared kits?** Yes, 97 shared near-duplicate clusters; results barely change (0.933 with them).
58. **How did you detect language?** Visible text from the saved HTML (parsed as text, scripts removed), langdetect with a fixed seed, at least 30 letters.
59. **Why doesn't the URL model drop on other languages?** URL features are character statistics and a few English keywords, largely independent of page language.
60. **Why no time split?** Phish360 has no per-sample dates.

### I. Brand identification
61. **How does brand ID work?** 15-class MobileNetV3 with class-weighted cross-entropy; accuracy 0.872, macro-F1 0.802.
62. **Why is macro-F1 lower than accuracy?** Accuracy is dominated by the large "other" class; macro-F1 weights every brand equally, so small hard brands pull it down.
63. **What is open-set recognition?** Recognising known classes while rejecting unknown ones; we used max-softmax confidence, AUROC 0.828.

### J. Demo and deployment
64. **How does the demo work?** The browser decodes the screenshot, letterboxes it with a JavaScript port of Pillow's resize, and runs the ONNX model with WebAssembly. Nothing is uploaded.
65. **How do you know it matches Python?** Bit-identical preprocessing on 23 images; probability difference < 10⁻⁶; self-test passes in Chrome and Edge.
66. **Why not quantise?** Int8 dropped validation AUC from 0.964 to 0.633.

### K. Ethics and safety
67. **Did you visit phishing sites?** No. Only the downloaded datasets; URLs and HTML were treated as text and never opened.
68. **Do you publish phishing content?** No raw screenshots, URLs or HTML in the repo; the live check used only genuine websites.

### L. Hard / "gotcha" questions
69. **Your CNN just learned page density. Isn't it useless?** It beats the density floor clearly (0.967 vs 0.853) and fusion with URLs is strong. But on shortcut-hard pages it falls to 0.809, so as a standalone detector it's unreliable — which we demonstrate rather than hide.
70. **How would you fix the shortcut?** Add legitimate login pages (and phishing homepage clones) to training and testing so density stops predicting the label; possibly crop to the login region or use a logo-vs-domain check like Phishpedia.
71. **Why not train a bigger model on a GPU?** No GPU. A bigger model would likely learn the same shortcut better; the data, not the capacity, is the main limitation.
72. **Could an attacker fool it?** Probably: padding a phishing page with homepage-like content already fools it (homepage clones are the missed pages). We did no adversarial testing.
73. **Why is your test set small for some subgroups?** Per-language and per-brand counts are small; we report confidence intervals and don't interpret those.
74. **What would you do with more time?** Collect legitimate login pages, dated samples for a real time split, adversarial tests, fine-tune larger backbones on GPU, logo-domain consistency check.
75. **What's the difference between validation and test?** Validation is used repeatedly for decisions; test only once, for the final unbiased estimate.
76. **Why ROC-AUC and not just F1?** AUC is threshold-free and insensitive to class balance; F1 depends on the chosen threshold.
77. **Explain how you computed 77%.** Choose the threshold where 1% of legit test pages are flagged; 77% of phishing pages score above it (late fusion, mean of 3 seeds).
78. **Why does the GitHub homepage score 90%?** It's mostly empty with a sign-up box, which looks like the sparse phishing pages the model learned.

### M. Literature review
79. **What did Phish-IRIS (2018) do?** Built a 14-brand screenshot dataset and classified it with compact colour and edge descriptors (MPEG-7 style) using SVM and random forests. Hand-made features, no deep network.
80. **What is VisualPhishNet (2020)?** A deep network trained to measure visual similarity between a page and a list of protected brand pages; a page that looks like PayPal but isn't PayPal's site is flagged.
81. **What is Phishpedia (2021)?** Detects the brand logo on a page, identifies the brand, and checks whether the page's domain belongs to that brand. Combines vision with a domain check.
82. **What is CrossPhire (2026)?** The Phish360 authors' detector that learns jointly from URL, HTML and screenshot; the same paper released Phish360.
83. **How is your work different from these?** We don't propose a new detector. We measure how trustworthy screenshot detection is: leak-free splits, a shortcut floor, cross-dataset and cross-language tests, and explanations of what the CNN relies on.
84. **Why does Phishpedia's idea relate to your finding?** Our CNN ignores logos and keys on page sparsity. A logo-plus-domain check, like Phishpedia's, targets the brand directly and would avoid flagging genuine login pages.

---

## Part 8. Where things are in the code

| Topic | File |
|---|---|
| Index, labels | `src/build_index.py` |
| Trivial features + pHash | `src/image_stats.py` |
| Leakage groups | `src/dedup.py` |
| Shortcut floor | `src/shortcut_check.py` |
| Splits | `src/make_splits.py` |
| URL features / models | `src/url_features.py`, `src/train_url.py` |
| Letterbox preprocessing | `src/preprocess_images.py` |
| CNN + MobileNetV3 training | `src/train_image.py` |
| Frozen embeddings + heads | `src/embed_images.py`, `src/train_frozen.py` |
| Fusion | `src/train_fusion.py` |
| Final test + CIs | `src/evaluate.py` |
| Generalization | `src/generalization.py`, `src/page_language.py` |
| Brand ID | `src/brand.py` |
| Grad-CAM, occlusion, border test | `src/explain.py` |
| Robustness | `src/robustness.py` |
| ONNX export, demo | `src/export_onnx.py`, `web/` |
| Full pipeline | `run_all.sh` |
