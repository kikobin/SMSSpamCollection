# Spam Message Classification Project
# Educational Practice - Machine Learning

import json
import os
import string

import joblib
import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns

from nltk.corpus import stopwords
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, auc, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

nltk.download('stopwords', quiet=True)

# load stopwords once so clean_text() doesn't rebuild the set on every call
STOP_WORDS = set(stopwords.words('english'))


# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────

def load_data():
    # dataset from Kaggle: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
    # download spam.csv manually and put it in the same folder as this script
    local_path = 'spam.csv'

    if not os.path.exists(local_path):
        print("ERROR: 'spam.csv' not found.")
        print("Download it from Kaggle:")
        print("  https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
        print("Place spam.csv in the same folder as main.py and run again.\n")
        raise SystemExit(1)

    df = pd.read_csv(local_path, encoding='latin-1')
    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
    print(f"Dataset loaded: {df.shape[0]} rows")
    return df


# ─────────────────────────────────────────────
# 2. DATA PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df):
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicates, {len(df)} rows left")
    df['label_enc'] = df['label'].map({'spam': 1, 'ham': 0})
    print("Class distribution:")
    print(df['label'].value_counts())
    return df


def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return ' '.join(w for w in text.split() if w not in STOP_WORDS)


# ─────────────────────────────────────────────
# 3. TRAIN/TEST SPLIT + TF-IDF
# ─────────────────────────────────────────────

def prepare_features(df):
    print("\nCleaning text...")
    df = df.copy()
    df['clean_msg'] = df['message'].apply(clean_text)

    X, y = df['clean_msg'], df['label_enc']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf  = tfidf.transform(X_test)

    print(f"Train size: {X_train_tfidf.shape}, Test size: {X_test_tfidf.shape}")
    return X_train_tfidf, X_test_tfidf, y_train, y_test, tfidf


# ─────────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────────

def train_naive_bayes(X_train, y_train):
    print("\nTraining Naive Bayes...")
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    return nb


def train_logistic_regression(X_train, y_train):
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    return lr


def train_svm(X_train, y_train):
    print("Training SVM...")
    # LinearSVC is fast on sparse TF-IDF; CalibratedClassifierCV adds predict_proba
    svm = CalibratedClassifierCV(LinearSVC(max_iter=2000, random_state=42))
    svm.fit(X_train, y_train)
    return svm


def train_random_forest(X_train, y_train):
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    return rf


def train_xgboost(X_train, y_train):
    if not HAS_XGB:
        print("XGBoost not installed — skipping. (pip install xgboost to include it)")
        return None
    print("Training XGBoost...")
    xgb = XGBClassifier(
        n_estimators=100, random_state=42,
        eval_metric='logloss', verbosity=0,
    )
    xgb.fit(X_train, y_train)
    return xgb


# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, name):
    preds = model.predict(X_test)
    acc  = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec  = recall_score(y_test, preds)
    f1   = f1_score(y_test, preds)

    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-score : {f1:.4f}")
    print(f"\n{classification_report(y_test, preds, target_names=['ham', 'spam'])}")

    return {
        'model': name, 'accuracy': acc, 'precision': prec,
        'recall': rec, 'f1': f1, 'preds': preds,
    }


def show_plot():
    try:
        plt.show()
    except Exception:
        pass
    plt.close()


def plot_confusion_matrix(y_test, preds, name):
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
    plt.title(f'Confusion Matrix — {name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    fname = f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
    plt.savefig(fname)
    print(f"Saved: {fname}")
    show_plot()


def plot_roc_curves(models_data, X_test, y_test):
    plt.figure(figsize=(8, 6))
    for entry in models_data:
        probs = entry['model_obj'].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{entry['name']} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves — All Models')
    plt.legend()
    plt.tight_layout()
    plt.savefig('roc_curves.png')
    print("Saved: roc_curves.png")
    show_plot()


# ─────────────────────────────────────────────
# 6. PREDICTION FUNCTION
# ─────────────────────────────────────────────

def predict_message(message, model, tfidf):
    cleaned = clean_text(message)
    vec  = tfidf.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    label = 'SPAM' if pred == 1 else 'HAM (not spam)'
    print(f"\nMessage : \"{message}\"")
    print(f"Result  : {label}  ({prob[pred]*100:.1f}% confidence)")
    return pred


# ─────────────────────────────────────────────
# 7. SAVE ALL MODELS
# ─────────────────────────────────────────────

def save_all_models(results, models, tfidf):
    for name, model in models.items():
        fname = name.lower().replace(' ', '_') + '.pkl'
        joblib.dump(model, fname)
        print(f"Saved: {fname}")

    joblib.dump(tfidf, 'tfidf_vectorizer.pkl')

    # strip the 'preds' array before writing JSON
    results_json = [{k: v for k, v in r.items() if k != 'preds'} for r in results]
    with open('model_results.json', 'w') as f:
        json.dump(results_json, f, indent=2)
    print("Saved: model_results.json")

    best = max(results, key=lambda x: x['f1'])
    best_model = models[best['model']]
    joblib.dump(best_model, 'best_model.pkl')
    print(f"\nBest model: {best['model']} (F1={best['f1']:.4f})")
    print("Saved: best_model.pkl, tfidf_vectorizer.pkl")
    return best_model


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':

    df = load_data()
    df = preprocess(df)
    X_train, X_test, y_train, y_test, tfidf = prepare_features(df)

    nb_model  = train_naive_bayes(X_train, y_train)
    lr_model  = train_logistic_regression(X_train, y_train)
    svm_model = train_svm(X_train, y_train)
    rf_model  = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    all_models = {
        'Naive Bayes':         nb_model,
        'Logistic Regression': lr_model,
        'SVM':                 svm_model,
        'Random Forest':       rf_model,
    }
    if xgb_model is not None:
        all_models['XGBoost'] = xgb_model

    all_results = [evaluate_model(m, X_test, y_test, n) for n, m in all_models.items()]

    for name in all_models:
        result = next(r for r in all_results if r['model'] == name)
        plot_confusion_matrix(y_test, result['preds'], name)

    roc_data = [{'model_obj': m, 'name': n} for n, m in all_models.items()]
    plot_roc_curves(roc_data, X_test, y_test)

    best_model = save_all_models(all_results, all_models, tfidf)

    print("\n--- Testing prediction function ---")
    predict_message("Congratulations! You've won a FREE iPhone. Click here now!", best_model, tfidf)
    predict_message("Hey, are we still meeting for lunch tomorrow?", best_model, tfidf)
    predict_message("URGENT: Your bank account has been suspended. Verify now.", best_model, tfidf)
    predict_message("Can you send me the homework for tomorrow please", best_model, tfidf)

    print("\n✓ All done! Launch the web app with:  streamlit run app.py")
