# Presentation Script (key points)

**Total: about 10 minutes** for 15 slides, then questions. The deck follows the standard research flow: Introduction → Motivation → Problem Statement → Research Objectives → Literature Review → Proposed Method → Results → Conclusion → References. Bold = the one line to say if you blank. Arrows (→) bridge to the next slide.

---

**1. Title** · 30 s
- Good morning. I'm Yousuf Sharif Fahim; my teammate is Nusrat Jahan Tanha.
- **"Our project detects phishing web pages from screenshots with neural networks, and checks what the network really learns."**
- → "Here's how the talk is organised."

**2. Outline** · 15 s
- Nine parts, the usual research flow: from the problem and past work to our method, results and conclusion.
- → "First, what the project is."

**3. 01 · Introduction** · 40 s
- Three parts: screenshot models (a CNN from scratch, a fine-tuned MobileNetV3, frozen ResNet18 and a Vision Transformer), a URL model with fusion, and a browser demo.
- **"We trained them on about 10,700 web-page screenshots and tested how far they can be trusted."**
- Built carefully: leak-free splits, three training runs per model, test set used once.
- → "Why screenshots at all?"

**4. 02 · Motivation** · 45 s
- **"An attacker can change a web address in minutes, but the page must still look like the brand."**
- Fake designs are reused for years: we found 97 identical phishing designs in both a 2018 and a 2020–23 dataset.
- Real need: people judge a site by its look, so a detector that sees what the user sees could warn them.
- → "But there's a problem with the published results."

**5. 03 · Problem Statement** · 45 s
- Screenshot detectors report 98–99%, but three problems can inflate that.
- **Leaky test sets:** 15.5% of the official test pages have a copy in training.
- **Shortcuts:** file size and colour alone give 0.85, because legit pages are busy homepages and phishing pages are sparse forms.
- **Untested generalization:** other eras and languages are rarely checked.
- → "So we set four goals."

**6. 04 · Research Objectives** · 30 s
- **"Build a fair benchmark; compare and fuse models; test generalization; explain the model and ship a demo."**
- → "Here's what earlier work did."

**7. 05 · Literature Review** · 50 s
- 2018 Phish-IRIS used hand-made colour and edge features. 2020 VisualPhishNet learned visual similarity to known brands. 2021 Phishpedia checks the logo against the domain. 2026 CrossPhire combines URL, HTML and screenshot, and released our main dataset.
- **"The gap: accuracy is reported, but leakage, shortcuts, languages and what the network relies on are rarely checked."**
- So our contribution is the careful evaluation, not a new architecture.
- → "Our method has two steps."

**8. 06 · Proposed Method, Data** · 45 s
- **"Step one: make the test fair before training anything."**
- An image fingerprint finds copies; same-site pages are linked; each group stays in one split, so zero copies cross.
- We removed blank screenshots and measured the shortcut floor: 0.85 is the bar every network must beat.
- → "Step two, the models."

**9. 06 · Proposed Method, Models** · 55 s
- Screenshots resized to 224 by 224 keeping their shape, light augmentation, no flips because layout has meaning.
- Three image approaches; **the pretrained MobileNetV3 we fine-tuned is our main model, and it beat the CNN from scratch, 0.967 to 0.939.**
- URL side: 29 text features with LightGBM and an MLP; we never visit the URLs.
- Fusion: early joins the features; late averages the predictions.
- → "Now the results."

**10. 07 · Results, Accuracy** · 50 s
- The bars: phishing caught when only 1 in 100 legitimate pages may be flagged.
- Screenshot and URL tie at about 0.96 ROC-AUC.
- **"They make different mistakes, so fusion reaches 0.984 and catches 77%."**
- → "But what does the CNN actually look at?"

**11. 07 · Results, Explainability** · 55 s
- Grad-CAM shows the network looks below the login form, not at the logo.
- **"Real login pages of GitHub, Google, PayPal and others all score 98 to 100% phishing."**
- Copied homepages slip through, and accuracy drops from 0.967 to 0.809 where the shortcut fails.
- It learned "login page", not "fake brand". That's why it needs the URL.
- Optional live demo here: Wikipedia, then the GitHub login.
- → "How does it handle new data?"

**12. 07 · Results, Generalization** · 40 s
- Another dataset: 0.93 and 0.91. Other languages: 0.964 drops to 0.940.
- **"It still ranks well, but at the strict setting it catches about half as much."**
- The URL model holds on other languages; fusion stays at 0.978.
- → "To conclude."

**13. 08 · Conclusion** · 40 s
- **Fusion works. The CNN partly learned a shortcut. It weakens on new data.**
- Next steps: legitimate login pages in training, evasion tests, dated data, larger models on a GPU.

**14. 09 · References** · 10 s
- "These are our main references." Don't read them aloud.

**15. Thank you** · 10 s
- **"Thank you. I'm happy to take questions."**

---

## Backup slides (only if asked)

| Question about | Go to |
|---|---|
| Exact scores, every model | Slide 17 |
| Robustness, blur, compression | Slide 18 |
| Brand identification, unknown brands | Slide 19 |
| Training details (loss, optimizer, lr, epochs) | Slide 20 |
| Leakage or splits | Slide 8 |
| Why fusion helps | Slide 10 |
| What the model looks at | Slide 11 |

Slide 16 is only the "Backup slides" divider: skip past it.

## If you blank on a question
1. Repeat the question back slowly; it buys time.
2. Tie it to one of the three messages: fusion works / shortcut / honest evaluation.
3. If you don't know, say so and say how you'd find out ("I'd check that by…"). That scores better than guessing.
