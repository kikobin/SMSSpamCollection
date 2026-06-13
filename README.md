# Spam Message Classification

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

Given an SMS message, the project predicts whether it's **spam** or **ham** (a normal message).
We trained and compared **5 models** — Naive Bayes, Logistic Regression, SVM, Random Forest, XGBoost —
and built an interactive **Streamlit web app** to demo the results.

Built for our educational practice at university, Summer 2025–2026.

---

## Team Members

- Beknur Nurmukhan
- Amina Temesh
- Iltifat Yerkinkyzy

---

## Dataset

We used the **SMS Spam Collection Dataset** from Kaggle.

- 5,574 SMS messages total
- 2 classes: `spam` and `ham`
- About 13% spam, 87% ham (imbalanced)
- Source: [Kaggle — SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

**You need to download the dataset manually** (Kaggle requires a login):
1. Go to the link above and download `spam.csv`
2. Place it in the same folder as `main.py`
3. Run the script — it will find the file automatically

---

## How to Install and Run

**1. Get the repository via GitHub Classroom**

The team leader opens the GitHub Classroom invite link, creates the team, and GitHub generates the repository automatically. All team members clone that repository:

```bash
git clone <your-github-classroom-repo-url>
cd <repo-folder>
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Train the models**
```bash
python main.py
```

This runs the full pipeline: loads data, trains all 5 models, prints metrics, saves plots and `.pkl` files.

**4. Launch the web app**
```bash
streamlit run app.py
```

Opens at `http://localhost:8501` — type any message and see the result live.

---

## Project Structure

```
spam-classification/
│
├── main.py                  # training pipeline — run this first
├── app.py                   # Streamlit web app
├── requirements.txt         # dependencies
├── README.md                # this file
│
│   (generated after running main.py)
├── naive_bayes.pkl
├── logistic_regression.pkl
├── svm.pkl
├── random_forest.pkl
├── xgboost.pkl              # only if xgboost is installed
├── best_model.pkl           # copy of the winning model
├── tfidf_vectorizer.pkl
├── model_results.json       # accuracy/F1 for all models (used by the app)
│
├── confusion_matrix_*.png
└── roc_curves.png
```

---

## How It Works

1. Load and clean the dataset (remove duplicates, fix labels)
2. Clean text — lowercase, remove punctuation, remove stopwords
3. Convert text to numbers using **TF-IDF vectorization** (5,000 features)
4. Split data: 80% train / 20% test (stratified)
5. Train **5 models**: Naive Bayes, Logistic Regression, SVM, Random Forest, XGBoost
6. Evaluate with accuracy, precision, recall, F1-score, confusion matrix, ROC curve
7. Save all models to `.pkl` files; best model selected by F1-score
8. Interactive Streamlit app shows live predictions with word-level explanations

---

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Naive Bayes | ~97.1% | ~1.000 | ~0.876 | ~0.934 |
| Logistic Regression | ~97.8% | ~0.981 | ~0.930 | ~0.955 |
| SVM | ~98.2% | ~0.987 | ~0.940 | ~0.963 |
| Random Forest | ~97.4% | ~1.000 | ~0.893 | ~0.944 |
| XGBoost | ~97.6% | ~0.984 | ~0.912 | ~0.947 |

SVM came out on top by F1-score and is saved as the best model.

---

## Web App Features

- **Live prediction** — type any message, see SPAM / HAM with confidence %
- **Word-level explanation** — color-coded chips show which words pushed toward spam or ham
- **Model selector** — compare predictions across all 5 trained models
- **Model comparison chart** — Accuracy & F1 bar chart for all models
- **Word clouds** — visual vocabulary comparison: spam vs ham

---

## Technologies Used

| Library | Purpose |
|---|---|
| Python 3 | main language |
| pandas | data loading and preprocessing |
| scikit-learn | TF-IDF, models, metrics |
| NLTK | stopwords removal |
| matplotlib / seaborn | plots and visualizations |
| joblib | saving models |
| streamlit | interactive web app |
| wordcloud | spam/ham word cloud visualizations |
| xgboost | XGBoost classifier (optional) |

---

## Example Output

```
Message : "Congratulations! You've won a FREE iPhone. Click here now!"
Result  : SPAM  (97.3% confidence)

Message : "Hey, are we still meeting for lunch tomorrow?"
Result  : HAM (not spam)  (99.1% confidence)
```

---

## Notes

- `random_state=42` is set everywhere for reproducible results
- The dataset is imbalanced (~87% ham), so we focus on F1 rather than accuracy alone
- TF-IDF is fitted on training data only — fitting on full data before splitting would leak test info into the model
- SVM uses `LinearSVC` wrapped in `CalibratedClassifierCV` for fast training with probability output
- Stopwords are loaded once at module level, not inside the cleaning function (significant speedup on 5k rows)
