import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


# ================================
# 1. LOAD YOUR LABELED DATA
# ================================
df = pd.read_csv("data/merchant_labels.csv")

df["merchant"] = df["merchant"].astype(str)
df["category"] = df["category"].astype(str)

# Drop empty category rows (if any)
df = df[df["category"].str.strip() != ""]


# ================================
# 2. TRAIN/TEST SPLIT
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    df["merchant"], df["category"], test_size=0.2, random_state=42
)


# ================================
# 3. CREATE TF-IDF + LOGISTIC MODEL
# ================================
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),     # unigrams + bigrams → best for merchant names
        min_df=1,
        stop_words=None
    )),
    ("clf", LogisticRegression(max_iter=200))
])


# ================================
# 4. TRAIN THE MODEL
# ================================
model.fit(X_train, y_train)


# ================================
# 5. EVALUATE
# ================================
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

print("\n============================================")
print(" MODEL TRAINED SUCCESSFULLY")
print(" Accuracy:", round(acc * 100, 2), "%")
print("============================================")
print("\nClassification Report:")
print(classification_report(y_test, preds))


# ================================
# 6. SAVE MODEL
# ================================
joblib.dump(model, "models/category_classifier.joblib")

print("\nSaved model → models/category_classifier.joblib")
