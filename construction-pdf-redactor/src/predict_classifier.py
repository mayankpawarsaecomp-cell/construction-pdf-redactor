import os
import pickle
import pandas as pd
from extract_text import extract_text_from_pdf
from dataset_loader import (extract_sheet_code, get_keyword_score_string,
                             clean_text, KEYWORDS, FILENAME_KEYWORDS)

TEST_FOLDER = "dataset/Data to be Classified and Redacted"
vectorizer  = pickle.load(open("models/vectorizer.pkl", "rb"))
model       = pickle.load(open("models/classifier.pkl", "rb"))

# Hard rules: if keyword count exceeds this, skip ML entirely
HARD_KEYWORD_THRESHOLD = 4
CONFIDENCE_THRESHOLD   = 0.55

def hard_rule_classify(filename, text, title_text):
    """Returns (class, reason) if a hard rule fires, else (None, None)."""
    name_lower = filename.lower()

    # Rule 1: filename contains full discipline word
    for word, cls in FILENAME_KEYWORDS.items():
        if word in name_lower:
            return cls, f"filename_word:{word}"

    # Rule 2: very strong keyword dominance in text
    combined = (text + " " + title_text * 3).lower()
    scores = {cls: sum(combined.count(w) for w in words)
              for cls, words in KEYWORDS.items()}
    best_cls  = max(scores, key=scores.get)
    best_score = scores[best_cls]
    second     = sorted(scores.values(), reverse=True)[1]

    # Fire if top class has 4+ hits AND is 2x the next class
    if best_score >= HARD_KEYWORD_THRESHOLD and best_score >= second * 2:
        return best_cls, f"keyword_dominance:{best_score}"

    return None, None

def keyword_vote(text, title_text):
    combined = (text + " " + title_text * 3).lower()
    scores = {cls: sum(combined.count(w) for w in words)
              for cls, words in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None

results = []

for file in sorted(os.listdir(TEST_FOLDER)):
    if not file.endswith(".pdf"):
        continue
    path = os.path.join(TEST_FOLDER, file)

    try:
        full_text, title_text = extract_text_from_pdf(path)
        full_text  = clean_text(full_text)
        title_text = clean_text(title_text)
    except Exception as e:
        print(f"ERROR {file}: {e}")
        continue

    sheet_code, sheet_class = extract_sheet_code(file, full_text)
    keyword_boost = get_keyword_score_string(full_text, title_text)

    # ── Stage 1: hard rules (no ML needed) ──────────────────────────────
    hard_class, hard_reason = hard_rule_classify(file, full_text, title_text)
    if hard_class:
        results.append({
            "filename": file,
            "predicted_class": hard_class,
            "confidence": 0.99,
            "method": f"hard_rule:{hard_reason}",
        })
        print(f"{file:55s} → {hard_class:20s} [HARD RULE: {hard_reason}]")
        continue

    # ── Stage 2: ML prediction ───────────────────────────────────────────
    combined_input = (
        file + " " +
        sheet_code + " " + sheet_class + " " +
        title_text + " " + title_text + " " + title_text + " " +
        keyword_boost + " " +
        full_text
    )
    vec  = vectorizer.transform([combined_input])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec).max()

    final_class = pred
    method = "ml"

    # ── Stage 3: override if ML uncertain ───────────────────────────────
    if prob < CONFIDENCE_THRESHOLD:
        if sheet_class:
            final_class = sheet_class
            method = f"sheet_code:{sheet_code}"
        else:
            kw = keyword_vote(full_text, title_text)
            if kw:
                final_class = kw
                method = "keyword_fallback"

    results.append({
        "filename": file,
        "predicted_class": final_class,
        "confidence": round(prob, 3),
        "method": method,
    })
    print(f"{file:55s} → {final_class:20s} ({round(prob,3)}) [{method}]")

df = pd.DataFrame(results)
df.to_csv("outputs/predictions.csv", index=False)
print(f"\nDone. {len(df)} predictions saved.")