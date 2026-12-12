# Presentation Script (key points)

**Total: about 8–9 minutes** for 12 slides, then questions. Bold = the one line to say if you blank. Arrows (→) are your bridge to the next slide.

---

**1. Title** · 30 s
- Good morning. I'm Yousuf Sharif Fahim; my teammate is Nusrat Jahan Tanha.
- **"We tested whether a neural network can detect phishing websites from a screenshot alone, and what it actually learns."**
- → "Why screenshots at all?"

**2. Problem** · 45 s
- **"An attacker can change a URL in seconds, but the page must still look like the brand."**
- Four questions: screenshot vs URL and fusion; another dataset; other languages; and most important, Q4, what the CNN looks at.
- Our contribution is a careful, honest evaluation, not a new architecture.
- → "We used two public datasets."

**3. Data and leakage** · 50 s
- Phish360: about 10,700 samples, 2020–23, URL + HTML + screenshot. Phish-IRIS: about 2,800 screenshots from 2018.
- **"The official split leaked: 15.5% of test pages had a copy in training."**
- Fix: an image fingerprint finds copies, same-domain pages are linked, and each group goes entirely into train, validation or test. Zero groups cross.
- → "Before training, we checked for shortcuts."

**4. Shortcut floor** · 45 s
- **"File size, whiteness and colour alone already give 0.85, with no neural network."**
- Legitimate pages here are busy homepages; phishing pages are sparse login forms. Phish-IRIS is even worse: 0.995.
- So 0.85 is the floor every model must beat.
- → "Here are our models."

**5. Models** · 55 s
- Screenshots letterboxed to 224 by 224, light augmentation, no flips because layout has meaning.
- **"A small CNN from scratch, a pretrained MobileNetV3 we fine-tuned (our main model), and frozen ResNet18 and a Vision Transformer."**
- URL side: 29 text features with LightGBM and an MLP; we never visit the URLs.
- Fusion: early joins the features; late averages the two predictions.
- → "Which image network worked best?"

**6. Transfer learning** · 40 s
- **"Pretrained wins: 0.967 versus 0.939 from scratch."** ImageNet features transfer to screenshots.
- The curves show overfitting after epoch 5 to 8; early stopping keeps the best epoch.
- → "Now the main comparison."

**7. Main result** · 55 s
- Bars: phishing caught when only 1 in 100 legitimate pages may be flagged.
- Screenshot and URL are statistically tied: 0.967 and 0.961.
- **"Combining them catches 77%, against 59% and 47% alone. They make different mistakes."**
- Test set used once, averaged over three runs.
- → "But what is the CNN actually looking at?"

**8. Grad-CAM** · 55 s
- Grad-CAM highlights the regions that pushed the decision.
- **"On phishing pages it looks below the login form, not at the logo."**
- Where the simple statistics point the wrong way, it drops from 0.967 to 0.809.
- False alarms are real login pages; misses are copies of busy homepages.
- → "We tested this on real websites."

**9. Live check** · 50 s (+ optional live demo)
- Eleven genuine websites through our deployed model. Wikipedia, BBC, our university: 0%.
- **"Every real login page, from GitHub to PayPal, scores about 98 to 100% phishing."**
- It learned "login page", not "fake brand". That's why it must be combined with the URL.
- Optional live: drop the Wikipedia screenshot, then the GitHub login.
- → "How does it handle new data?"

**10. Generalization** · 40 s
- Other dataset: 0.93 and 0.91. English-trained, tested on other languages: 0.94.
- **"Ranking holds, but at the strict setting it catches about half as much."**
- The URL model doesn't drop on languages; fusion stays at 0.98.
- → "To sum up."

**11. Findings and limits** · 40 s
- **Fusion works; the CNN partly learned a shortcut; it weakens under shift.**
- Limits, said confidently: dataset bias we measured but couldn't remove, Phish-IRIS caveats, no dates or attacker tests, CPU only.

**12. Thank you** · 10 s
- **"Thank you. I'm happy to take questions."**

---

## Backup slides (only if asked)

| Question about | Go to |
|---|---|
| Robustness, blur, compression | Slide 14 |
| Brand identification, unknown brands | Slide 15 |
| Training details (loss, optimizer, lr, epochs) | Slide 16 |
| Leakage or splits | Slide 3 |
| Why fusion helps | Slide 7 |
| What the model looks at | Slides 8–9 |

Slide 13 is just the "Backup slides" divider: skip past it.

## If you blank on a question
1. Repeat the question back slowly; it buys time.
2. Tie it to one of the three messages: fusion works / shortcut / honest evaluation.
3. If you don't know, say so and say how you'd find out ("I'd check that by…"). That scores better than guessing.
