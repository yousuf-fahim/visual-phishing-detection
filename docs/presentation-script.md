# Presentation Script (key points)

**Total: about 11 minutes**, then questions. Bold = the one line to say if you blank. Arrows (→) are your bridge to the next slide. Speak to the room, glance at the bold line.

---

**1. Title** · 30 s
- Good morning. I'm Yousuf Sharif Fahim; my teammate is Nusrat Jahan Tanha.
- **"We tested whether a neural network can detect phishing websites from a screenshot alone, and what it actually learns."**
- There's a live demo; I'll show it near the end.
- → "Here's how the talk is organised."

**2. Outline** · 15 s
- Problem, data, models, results, and what the network learned.
- → "First, why screenshots at all?"

**3. Problem** · 45 s
- **"An attacker can change a URL in seconds, but the page must still look like the brand."** So appearance is a natural signal.
- Four questions: screenshot vs URL and fusion; another dataset; other languages; and most important, what the CNN looks at.
- Our contribution is a careful, honest evaluation, not a new architecture.
- → "We used two public datasets."

**4. Data** · 45 s
- Phish360: about 10,700 samples, 2020 to 2023, with URL, HTML and screenshot. Phish-IRIS: about 2,800 screenshots from 2018.
- **"The official split leaks: 15.5% of its test pages have a copy in training."** That would inflate any score.
- → "So we rebuilt the splits."

**5. Splits** · 45 s
- Phishing kits are reused, so the same page appears many times.
- A perceptual hash is a 64-bit image fingerprint; six bits or fewer apart counts as a copy. Same domain also links pages.
- **"Each group of copies goes entirely into train, validation or test. Zero groups cross."**
- We also removed blank screenshots, which were almost all phishing.
- → "Before training anything, we checked for shortcuts."

**6. Shortcut floor** · 45 s
- **"File size, whiteness and colour alone already give ROC-AUC 0.85, with no neural network."**
- Why: legitimate pages here are busy homepages; phishing pages are sparse login forms.
- On Phish-IRIS it's 0.995, because the image format gives the label away.
- So 0.85 is the floor every model must beat.
- → "Here are the models we built."

**7. Models** · 60 s
- Screenshots are letterboxed to 224 by 224: resized keeping the shape, padded with grey. Light augmentation, no flips, because page layout has meaning.
- Three image approaches: **a small CNN from scratch, a pretrained MobileNetV3 we fine-tuned (our main model), and frozen ResNet18 and a Vision Transformer.**
- The URL side uses 29 text features with LightGBM and an MLP. We never visit the URLs.
- Fusion: early, which joins the features into one network; late, which averages the two predictions.
- → "Which image network worked best?"

**8. Transfer learning** · 45 s
- **"The pretrained network wins: 0.967 versus 0.939 for the CNN from scratch."** It already knows edges, text and layouts from ImageNet.
- The curves show overfitting after about epoch 5 to 8: training loss keeps falling, validation loss rises. Early stopping keeps the best epoch.
- → "Now the main comparison."

**9. Main result** · 60 s
- The bars show how much phishing we catch if we allow only 1 false alarm per 100 legitimate pages.
- Screenshot and URL are statistically tied: 0.967 and 0.961.
- **"Combining them catches 77%, against 59% for URL and 47% for the screenshot. They make different mistakes."**
- The test set was used only once, averaged over three runs.
- → "But what is the CNN actually looking at?"

**10. Grad-CAM** · 60 s
- Grad-CAM highlights the regions that pushed the decision.
- **"On phishing pages, it looks below the login form and at the footer, not at the logo."**
- On pages where the simple statistics point the wrong way, it drops from 0.967 to 0.809.
- Its false alarms are real login pages; its misses are copies of busy homepages.
- → "We tested this on real websites."

**11. Live check** · 45 s
- Eleven genuine websites through our deployed model.
- Wikipedia, BBC and our university's homepage: 0%.
- **"Every real login page, from GitHub, Google, Microsoft, PayPal and Facebook, scores about 98 to 100% phishing."**
- The model learned "login page", not "fake brand". That's why it must be combined with the URL.
- → "How does it handle new data?"

**12. Generalization** · 45 s
- Trained on one dataset, tested on the other: 0.93 and 0.91. Trained on English pages, tested on others: 0.94.
- **"Ranking mostly survives, but at the strict setting it catches about half as much."**
- The URL model doesn't drop on other languages, and fusion stays at 0.98.
- → "Let me show it working."

**13. Demo** · 45 s (+ live demo if possible)
- It runs entirely in the browser; nothing is uploaded.
- Live: drop the Wikipedia screenshot (about 0%), then the real GitHub login page (about 99%).
- **"Same pattern: it reacts to the login layout."**
- → "To sum up."

**14. Takeaways** · 45 s
- **Fusion works:** 0.984, 77% caught.
- **The CNN partly learned a shortcut.**
- It weakens under shift.
- Benchmarks need legitimate login pages and shortcut checks, not just accuracy.
- → "We're also clear about the limits."

**15. Limitations** · 30 s
- Dataset bias we measured but couldn't remove; Phish-IRIS caveats; no dates and no attacker testing; CPU only.
- → "Thank you."

**16. Thank you** · 10 s
- **"Thank you. I'm happy to take questions."**

---

## If a question comes up, jump to

| Question about | Go to |
|---|---|
| Robustness, blur, compression | Slide 17 |
| Brand identification, unknown brands | Slide 18 |
| Training details (loss, optimizer, lr, epochs) | Slide 19 |
| Leakage or splits | Slide 5 |
| Why fusion helps | Slide 9 |
| What the model looks at | Slides 10–11 |

## If you blank on a question
1. Repeat the question back slowly; it buys time.
2. Tie it to one of the three messages: fusion works / shortcut / honest evaluation.
3. If you don't know, say so and say how you'd find out ("I'd check that by…"). That scores better than guessing.
