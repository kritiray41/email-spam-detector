import joblib
from scipy.sparse import hstack
from src.preprocess import clean_text

best_model = joblib.load("models/spam_model.pkl")
lr_model = joblib.load("models/logistic_model.pkl")
word_tfidf = joblib.load("models/word_tfidf_vectorizer.pkl")
char_tfidf = joblib.load("models/char_tfidf_vectorizer.pkl")


def predict_spam(text: str) -> dict:
    cleaned = clean_text(text)
    vec = hstack([word_tfidf.transform([cleaned]), char_tfidf.transform([cleaned])])

    pred = int(best_model.predict(vec)[0])
    probs = lr_model.predict_proba(vec)[0]
    spam_prob = float(probs[1])
    ham_prob = float(probs[0])

    return {
        "label": "SPAM" if pred == 1 else "HAM",
        "confidence": round(spam_prob if pred == 1 else ham_prob, 4),
        "spam_probability": round(spam_prob, 4),
        "ham_probability": round(ham_prob, 4),
        "cleaned_text": cleaned,
    }


if __name__ == "__main__":
    print("\nEnter your email. Type END on a separate line when finished.\n")
    lines = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)

    result = predict_spam("\n".join(lines))
    print(f"\nResult: {result['label']} (confidence: {result['confidence'] * 100:.2f}%)")
    print(f"Cleaned text: {result['cleaned_text']}")