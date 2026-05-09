# Construction Plan Classifier & Redaction System

### vConstruct AIML Hackathon

---

## Problem Statement

The goal was to build an AI-based system to automatically process construction drawing PDFs in two tasks:

1. **Classification** — Given 20–30 unlabeled PDFs, classify each into one of six engineering disciplines: Architectural, Structural, Mechanical, Plumbing, Electrical, or Fire Protection.
2. **Redaction** — Before sharing drawings externally, detect and redact sensitive information (person names, phone numbers, emails, company names, addresses, project IDs) while keeping all technical drawing content intact.

---

## Approach

### Classification

We built a **hybrid pipeline** combining rule-based signals with machine learning:

* **Hard rules first** — if the filename contains a discipline word (e.g. `electricalplan.pdf`, `M-1 Mechanical Plan.pdf`) or a sheet code prefix (E→Electrical, M→Mechanical, FA→Fire Protection), we assign the class directly with high confidence, bypassing ML entirely.
* **ML fallback** — for ambiguous files, a TF-IDF vectorizer feeds a calibrated LinearSVC classifier trained on the labeled dataset.
* **Confidence fallback** — if ML confidence is below 0.55, we override with a keyword vote or sheet code match.

### Redaction

Sensitive patterns are only searched within known sensitive regions of the page, preventing false matches on drawing content like "BACK ELEVATION" or "GROUND FLOOR PLAN".

---

## Directory Structure

```
construction-plan-classifier/
│
├── dataset/
│   ├── Architectural/  
│   ├── Structural/
│   ├── Mechanical/
│   ├── Plumbing/
│   ├── Electrical/
│   ├── Fire Protection/
│   └── Data to be Classified and Redacted/   ← test PDFs to be redacted
│
├── src/
│   ├── extract_text.py         ← PDF text + title block extraction
│   ├── dataset_loader.py       ← loads training data, keyword features
│   ├── train_classifier.py     ← trains and saves the model
│   ├── predict_classifier.py   ← classifies test PDFs → predictions.csv
│   ├── redact_sensitive.py     ← detects and redacts sensitive info
│   └── run_redaction.py        ← runs redaction on all test PDFs
│
├── models/
│   ├── classifier.pkl          ← saved trained model
│   └── vectorizer.pkl          ← saved TF-IDF vectorizer
│
├── outputs/
│   ├── predictions.csv         ← classification results
│   └── redacted_pdfs/          ← redacted output PDFs
│
├── requirements.txt
└── README.md
```

---

## Score Improvement Journey

| Version  | Accuracy         | Macro F1       | Key Change                                                    |
| -------- | ---------------- | -------------- | ------------------------------------------------------------- |
| Baseline | 71%              | 0.73           | Logistic Regression + basic TF-IDF                            |
| v2       | 73%              | 0.74           | Switched to LinearSVC, added sheet codes                      |
| v3       | **88.13%** | **0.85** | Hard rule engine + title block extraction + keyword injection |

### Key improvements made

**1. Hard rule engine** — filenames like `electricalplan.pdf` or `M-1 Mechanical Plan.pdf` are classified directly without ML. This alone fixed several test file misclassifications.

**2. Sheet code detection** — regex matches prefixes like `E-201`, `FA5.01`, `M-1` in filenames and text. Maps to discipline class before ML runs.

**3. Title block extraction** — PyMuPDF clips rightmost 20% of each page separately. This text is triple-weighted in the TF-IDF input since it contains the strongest discipline signals.

**4. Keyword boost injection** — per-class keyword dictionaries (e.g. `sprinkler`, `hydrant` → Fire Protection) are counted and injected as repeated tokens into the TF-IDF input, amplifying discriminative terms.

**5. TF-IDF tuning** — `min_df=1` (keeps rare but highly discriminative terms), `ngram_range=(1,3)` (catches phrases like "fire alarm plan"), `sublinear_tf=True` (reduces dominance of high-frequency generic words).

---

## Redaction Strategy

### What gets redacted

| Category          | Examples                                   |
| ----------------- | ------------------------------------------ |
| Personal names    | `Elvis Alcequiez`,`John Smith P.E.`    |
| Phone & fax       | `703-691-3311`,`(540) 265-4444`        |
| Emails & websites | `john@firm.com`,`freecadflorplans.com` |
| Company names     | `ASCENT ENGINEERING GROUP`               |
| Addresses         | `10521 Rosehaven Street, Suite 200`      |
| City/State/ZIP    | `Fairfax, VA 22030`                      |
| Project numbers   | `2024-0030`                              |

### What is NOT redacted

Room labels, dimensions, elevation titles, grid references, scale notes, drawing titles — all technical content remains untouched.

---

## How to Run

### 1. Install dependencies

```bash
pip install requirements.txt
```

### 2. Create output folders

```bash
mkdir -p models outputs/redacted_pdfs
```

### 3. Train the classifier

```bash
python src/train_classifier.py
```

### 4. Classify test PDFs

```bash
python src/predict_classifier.py
```

Results saved to `outputs/predictions.csv`

### 5. Redact sensitive information

```bash
python src/run_redaction.py
```

Redacted PDFs saved to `outputs/redacted_pdfs/`

---

## Results

**Classification:** 88.13% accuracy · Macro F1: 0.85

**Redaction:** Successfully redacts person names, phone numbers, company names, addresses, and project IDs from title blocks while preserving all technical drawing content.
