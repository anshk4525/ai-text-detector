# Who Wrote This? An AI-Text Detector, and Where It Fails

**[Live demo](https://ai-text-detector-ak.streamlit.app/)** · **[Model on Hugging Face](https://huggingface.co/Derivative2005/ai-text-detector-distilbert)**

A detector that estimates whether a text was written by a human or by ChatGPT, built twice: once with classic ML (TF-IDF + logistic regression) and once by fine-tuning a transformer (DistilBERT) in PyTorch.

The detector scores **0.9995 AUC** on unseen answers. The more interesting part of the project is testing **who it wrongly accuses**.

> **Key finding:** a detector learns what the humans in its training data sound like and treats everyone else as suspicious. DistilBERT flagged **33% of essays by non-native English writers** as AI-generated, and **0%** of essays by native writers.

![The Editor's Desk app](images/app_screenshot.png)

---

## Results at a glance

| | TF-IDF + LR | DistilBERT |
|---|---|---|
| Test AUC (in-distribution) | 0.998 | **0.9995** |
| Test accuracy | — | **98.7%** |
| Training essays | 68,374 | **8,000** |
| Human Wikipedia-style answers wrongly flagged | 60.3% | **22.3%** |
| Human essays by **non-native** writers wrongly flagged | 6.6%* | **33.0%** |
| Human essays by **native** writers wrongly flagged | 0.0% | **0.0%** |
| ChatGPT essays caught | 16.1% | **83.9%** |

\*TF-IDF's low false-flag rate on essays isn't fairness: it caught only 16% of ChatGPT essays, so it was blind to this new kind of text.

---

## 1. Data

**HC3** (Human ChatGPT Comparison Corpus, Guo et al. 2023): 24,322 questions answered by both humans and ChatGPT, reshaped to one answer per row.

- **85,431 answers**: 58,546 human, 26,885 ChatGPT
- **5 sources**: Reddit ELI5 (17,112 questions), finance (3,933), medicine (1,248), open QA (1,187), Wikipedia computer science (842)
- **Split by question** (`GroupShuffleSplit`), so no question appears in both train and test: 68,374 train / 17,057 test, with the same 31% AI share in each

## 2. Finding and removing shortcuts

Before trusting any score, I checked whether the model could cheat:

| Shortcut | Evidence | Fix |
|---|---|---|
| **Length** | Word count alone reached 0.73 AUC | Kept as a baseline to beat; DistilBERT reads at most 256 tokens |
| **Spaces before punctuation** (`word .`) | Common in human answers, absent in ChatGPT's | Normalized punctuation spacing |
| **URL placeholders** (`url_0`) | In 11.7% of human answers vs 0.1% of AI answers | Removed |
| **"can not" vs "cannot"** | A spelling quirk that split by class | Normalized |

## 3. Baseline: TF-IDF + logistic regression

Word and bigram TF-IDF (100,000 features) with balanced class weights.

- **AUC 0.998**, precision 0.965, recall 0.977, F1 0.971 on the full test set

**Cross-source test:** trained on one source, tested on the others. Trained on Reddit, it wrongly flagged **22.9%** of human Wikipedia answers. Trained on open QA, it flagged 79–91% of humans from other sources.

![Cross-source false flags](images/cross_source_false_flags.png)

## 4. DistilBERT fine-tuning (PyTorch)

- `distilbert-base-uncased` with a classification head, a custom PyTorch training loop on Apple silicon (MPS)
- 8,000 training answers (stratified sample), max 256 tokens, AdamW (lr 2e-5), batch size 16, 2 epochs
- **About 7 minutes** of training on a MacBook (M5 Pro)

| Epoch | Train loss | Test AUC | Test accuracy |
|---|---|---|---|
| 1 | 0.109 | 0.9988 | 95.5% |
| 2 | 0.023 | 0.9997 | 98.7% |

Full test set (17,057 answers): **AUC 0.9995, accuracy 98.7%**.

## 5. Who gets falsely accused?

Human answers wrongly flagged as AI, with both models trained on the **same 8,000 answers**:

| Source | TF-IDF | DistilBERT | DistilBERT (balanced sources) |
|---|---|---|---|
| Reddit | 2.1% | 1.2% | 4.3% |
| Medicine | 2.1% | 0.8% | 0.4% |
| Finance | 5.5% | 2.0% | 2.1% |
| Open QA | 17.2% | 9.4% | 9.4% |
| **Wikipedia** | **60.3%** | **22.3%** | **17.3%** |

- **DistilBERT beat TF-IDF on every source.** Understanding language, not just counting words, cut Wikipedia false flags by 2.7×.
- **Formal writing is the weak spot.** Wikipedia humans made up only 72 of the 8,000 training answers; Reddit humans made up 4,819.
- **Balancing sources is not a free fix.** Capping each source at 1,600 answers lowered Wikipedia false flags to 17.3%, but raised Reddit's to 4.3% and lowered overall accuracy to 96.9%. (Only about 170 human Wikipedia answers are in the test set, so small differences may be noise.)

## 6. Bias test: non-native English writers

Tested on public essays from Liang et al. (2023), *GPT detectors are biased against non-native English writers*, which found that seven commercial detectors flagged an average of 61% of these TOEFL essays as AI.

| Essays | TF-IDF | DistilBERT | DistilBERT (balanced) |
|---|---|---|---|
| 91 TOEFL essays by **non-native** humans, wrongly flagged | 6.6% | **33.0%** | 50.5% |
| 70 college essays by **native** humans, wrongly flagged | 0.0% | **0.0%** | 8.6% |
| 31 ChatGPT college essays, caught | 16.1% | **83.9%** | 93.5% |

**Can a stricter threshold fix it?** No:

| Threshold | Non-native flagged | Native flagged | ChatGPT caught |
|---|---|---|---|
| 0.50 | 33.0% | 0% | 83.9% |
| 0.80 | 27.5% | 0% | 67.7% |
| 0.90 | 24.2% | 0% | 58.1% |
| 0.95 | 20.9% | 0% | 45.2% |
| 0.99 | 11.0% | 0% | 25.8% |

Even when the model must be 99% sure, 11% of non-native essays are still flagged and no native essays are, while AI detection falls to 26%. The gap never closes, and the model is often **confidently wrong**.

**Why:** non-native writers often use simpler, more common words and predictable sentence structures, which is statistically what ChatGPT's writing looks like.

The balanced model was worse for non-native writers, so the app uses the original DistilBERT model.

## 7. The app: The Editor's Desk

A Streamlit app that marks up a text like an editor:

- Highlights each sentence by how AI-like it reads (hover for its score)
- An overall AI probability with three bands: **Likely human** (<50%), **Uncertain** (50–95%), **Likely AI** (>95%)
- A sentence-by-sentence bar chart and a downloadable report
- The findings above, shown honestly in the app itself

Spot checks in the app:

| Text | Result |
|---|---|
| A paragraph I wrote | <1% · Likely human ✅ |
| 1 human sentence + 3 AI sentences | 69% · Uncertain ✅ |
| A short story written by AI | 18% · Likely human ❌ |

## Limitations

1. **Formal and non-native human writing gets falsely flagged** (Wikipedia 22.3%, TOEFL essays 33.0%).
2. **Newer AI models and new genres get missed.** The model was trained only on question-and-answer text from early-2023 ChatGPT. An AI-written short story scored 18%.
3. **Overconfident scores.** The model usually outputs near 0% or near 100%. A score of ">99%" means the model is confident, not that it is correct.
4. **Per-sentence scores are rougher than the overall score**, since the model was trained on full answers, not single sentences.

**This tool should never be used as proof that someone used AI.**

## Future work

- Calibrate scores (temperature scaling) so percentages match how often the model is right
- Train on newer AI models (GPT-4-class, Claude, Gemini) and more genres (essays, stories, emails)
- Add more formal and non-native human writing to training, and re-run the bias test

---

## Run it yourself

```bash
git clone https://github.com/anshk4525/ai-text-detector.git
cd ai-text-detector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install pandas scikit-learn matplotlib seaborn tqdm datasets huggingface_hub jupyter
```

The trained model (268 MB) is hosted on [Hugging Face](https://huggingface.co/Derivative2005/ai-text-detector-distilbert), and the app downloads it automatically on first run. To train it yourself instead, run `notebooks/04_distilbert.ipynb` (about 7 minutes on Apple silicon). Then:

```bash
streamlit run app.py
```

Set `USE_REAL_MODEL = False` at the top of `app.py` to try the interface with mock scores, without the model.

## Project structure

```
ai-text-detector/
├── app.py                      # Streamlit app (The Editor's Desk)
├── styles.css                  # App styling
├── .streamlit/config.toml      # App theme
├── requirements.txt
├── images/                     # Charts and screenshots
└── notebooks/
    ├── 01_explore_data.ipynb   # HC3 loading, reshaping, length shortcut
    ├── 02_baseline.ipynb       # Cleaning, grouped split, TF-IDF baseline, cross-source test
    ├── 03_pytorch_basics.ipynb # Tensors, autograd, training loops from scratch
    └── 04_distilbert.ipynb     # Fine-tuning, source comparison, bias tests
```

## References

- Guo, B. et al. (2023). *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection.* (HC3 dataset)
- Liang, W., Yuksekgonul, M., Mao, Y., Wu, E., & Zou, J. (2023). *GPT detectors are biased against non-native English writers.* Patterns.
- Sanh, V. et al. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.*

---

Built by **Ansh Kumar**, Computer Science and Mathematics at Rutgers University · [LinkedIn](https://www.linkedin.com/in/ansh-kumar-19b2b3213) · [GitHub](https://github.com/anshk4525)
