# Spam Message Classification
## Project Report — Educational Practice
### Summer Semester, 2025–2026

---

**Project Title:** Spam Message Classification Using Machine Learning

**Team Members:** Beknur Nurmukhan, Amina Temesh, Iltifat Yerkinkyzy

**Subject:** Educational Practice

**University:** Astana IT University (AITU)

**Date:** June 2026

---

## 1. Team Members and Contributions

| Team Member | Role | Specific Tasks | Contribution |
|---|---|---|---|
| Beknur Nurmukhan | Lead Developer | Found and downloaded the dataset; inspected class distribution; removed 403 duplicate rows; implemented label encoding (spam=1, ham=0); wrote the `clean_text()` function; fixed the `latin-1` encoding issue; set up TF-IDF vectorization; implemented stratified 80/20 train/test split; trained all 5 models (Naive Bayes, Logistic Regression, SVM, Random Forest, XGBoost); wrote all evaluation code; identified and fixed the data leakage bug; integrated the full pipeline | **45%** |
| Amina Temesh | ML Engineer | Selected and tuned all 5 models; generated confusion matrix heatmaps and ROC curves; tested and validated evaluation results; debugged the SVM probability calibration issue and the word-level explanation logic for tree-based models; saved models and results to disk | **30%** |
| Iltifat Yerkinkyzy | Frontend Developer | Built the entire Streamlit web application (`src/app.py`): designed the UI layout, implemented the SPAM/HAM badge with confidence progress bar, created the color-coded word chip system, built the model comparison bar chart, added word clouds, implemented example message buttons; wrote the README and project report | **25%** |
| | | **Total** | **100%** |

**Beknur Nurmukhan** was the lead developer and handled the largest part of the project. This included the full data pipeline (finding the dataset, cleaning, encoding), setting up the ML infrastructure (TF-IDF, train/test split), training all five models, and writing all evaluation code. Beknur also identified and fixed the data leakage bug where TF-IDF was incorrectly fitted on the full dataset before splitting. The preprocessing step took significant effort because the raw messages had a lot of noise — numbers, special characters, mixed casing — requiring several rounds of cleaning.

**Amina Temesh** was responsible for the machine learning side — selecting which five models to compare, tuning parameters, generating all visualizations (confusion matrices, ROC curves), and validating the results. Amina also debugged the SVM probability output issue and implemented the word-level explanation logic for different model types.

**Iltifat Yerkinkyzy** built the entire Streamlit web application — the frontend of the project. This included designing the layout, implementing the live prediction interface with confidence bars, creating the color-coded word chips that explain why a message was classified as spam or ham, the model comparison chart, word clouds, and the example message buttons. Iltifat also wrote the project report and README.

---

## 2. Project Overview

This project is about building a system that can automatically detect whether an SMS message is spam or not. Given a text message, the program outputs either "spam" or "ham" (a legitimate message), along with a confidence percentage.

We built this as part of our educational practice to apply machine learning techniques studied in class. The project goes through all the main stages of a real ML pipeline: collecting data, preprocessing, training models, evaluating results, and deploying a working interface. We trained and compared **five different models** to find the best performer, then built a Streamlit web application so anyone can test the classifier interactively.

---

## 3. Problem Statement

Spam messages are a real-world problem. People receive unwanted promotional texts, phishing attempts, and scam messages on their phones every day. Filtering these messages manually is not realistic, so automated classification systems are needed.

The goal of this project is to build a binary text classifier that takes an SMS message as input and predicts whether it is spam (label: 1) or ham (label: 0). This is a supervised learning problem — we have a labeled dataset, train models on it, then test how well they generalize to messages they have not seen before.

The challenge with this kind of task is that spam messages can vary a lot in structure and vocabulary. Some spam is obvious ("You've won a prize!"), but others try to look like normal messages. At the same time, a classifier that is too aggressive will start flagging real messages as spam. So we needed a good balance between catching spam while keeping false positives low.

---

## 4. Methodology

### 4.1 Overall Approach

We followed a standard machine learning workflow:

1. Load and explore the dataset
2. Clean and preprocess the text data
3. Convert text to numerical features using TF-IDF
4. Split data into training and test sets
5. Train five classification models
6. Evaluate and compare results across all models
7. Build a Streamlit web application for interactive prediction
8. Save all models to disk

### 4.2 Tools and Technologies

**Python** was the main programming language.

**pandas** was used for loading the dataset and all data manipulation — filtering duplicates, mapping labels, inspecting distributions.

**scikit-learn** is the core library we used for machine learning. It provided the TF-IDF vectorizer, four of the five classification models, the train/test split function, and all the evaluation metrics.

**NLTK** was used specifically for loading English stopwords, which are removed during preprocessing.

**XGBoost** is a gradient boosting library used for the fifth model. It is widely used in industry and competitions.

**Streamlit** is a Python library for building interactive web applications. We used it to create a live demo where any SMS message can be classified with one click.

**matplotlib**, **seaborn**, and **wordcloud** were used for visualizations — confusion matrices, ROC curves, and vocabulary word clouds.

**joblib** was used to save all trained models to disk.

### 4.3 Dataset

We used the **SMS Spam Collection Dataset**, a well-known benchmark available on Kaggle and UCI Machine Learning Repository. It contains 5,574 SMS messages manually labeled as spam or ham.

The dataset is imbalanced — about 87% of messages are ham and only 13% are spam. Just predicting "ham" for everything would give 87% accuracy, which sounds good but is useless. For this reason, we focused on F1-score in addition to accuracy.

| Class | Count | Percentage |
|---|---|---|
| Ham | 4,827 | 86.6% |
| Spam | 747 | 13.4% |
| **Total** | **5,574** | **100%** |

---

## 5. Data Preprocessing

Before training any model, the raw text had to be cleaned. The preprocessing pipeline does the following steps:

**Step 1 — Remove duplicates.** The dataset had 403 duplicate rows. Removed with `drop_duplicates()`, leaving 5,169 unique messages.

**Step 2 — Label encoding.** Original labels ("spam", "ham") converted to numbers: spam = 1, ham = 0.

**Step 3 — Lowercase conversion.** All text converted to lowercase so "FREE" and "free" are the same word.

**Step 4 — Punctuation removal.** All punctuation removed using Python's `string.punctuation` list.

**Step 5 — Stopword removal.** Common English stopwords ("the", "is", "a") removed using NLTK's stopword list. These words appear in almost every message and don't help distinguish spam from ham.

**Step 6 — TF-IDF Vectorization.** Text converted to a matrix of numerical features using `TfidfVectorizer`. TF-IDF gives higher weight to words that appear often in a specific message but are rare across all messages. We used the top 5,000 most frequent terms, resulting in approximately 4,135 training samples and 1,034 test samples.

---

## 6. Model Description

### 6.1 Naive Bayes

Naive Bayes is a probabilistic classifier based on Bayes' theorem. The "naive" assumption is that all features (words) are independent, which is not technically true for language but works surprisingly well in practice. We used `MultinomialNB`, designed for discrete data like TF-IDF scores. It was historically one of the first algorithms used in email spam filters.

### 6.2 Logistic Regression

Despite its name, Logistic Regression is a classification algorithm. It models the probability that a message belongs to the spam class using the logistic (sigmoid) function. We used `max_iter=1000` to ensure convergence. Logistic Regression is a standard baseline for text classification with well-calibrated probability estimates.

### 6.3 SVM (Support Vector Machine)

SVM finds the hyperplane that best separates the two classes with maximum margin. We used `LinearSVC` (optimized for sparse high-dimensional data like TF-IDF) wrapped in `CalibratedClassifierCV` to enable probability output. SVM is known to perform very well on text classification tasks.

### 6.4 Random Forest

Random Forest is an ensemble method that trains many decision trees and combines their predictions. We used 100 trees with `n_estimators=100`. Random Forest handles non-linear patterns well and is robust to overfitting thanks to the averaging of many independent trees.

### 6.5 XGBoost

XGBoost is a gradient boosting algorithm that builds trees sequentially, with each tree correcting the errors of the previous one. We used 100 estimators. XGBoost is widely used in competitions and production systems and often achieves top results on tabular data.

### 6.6 Why These Five Models?

We chose these models to cover a range of different approaches: probabilistic (Naive Bayes), linear (Logistic Regression, SVM), ensemble bagging (Random Forest), and ensemble boosting (XGBoost). This lets us compare different strategies on the same problem and find which type works best for spam detection.

---

## 7. Implementation

The project is split into two files: `main.py` for training and `app.py` for the web application.

**`main.py`** — Training pipeline:

- `load_data()` — Checks if the dataset file exists locally. Reads the file into a pandas DataFrame.
- `preprocess(df)` — Removes duplicates, adds the numeric label column, prints class distribution.
- `clean_text(text)` — Applies all text cleaning steps to a single message.
- `prepare_features(df)` — Applies cleaning to all messages, performs stratified 80/20 train/test split, fits TF-IDF on training data only.
- `train_naive_bayes()`, `train_logistic_regression()`, `train_svm()`, `train_random_forest()`, `train_xgboost()` — Each trains its respective model.
- `evaluate_model()` — Generates predictions and computes accuracy, precision, recall, F1-score.
- `plot_confusion_matrix()` — Draws and saves confusion matrix heatmaps.
- `plot_roc_curves()` — Plots all five models' ROC curves on one figure.
- `save_all_models()` — Saves each model as a separate `.pkl` file and writes `model_results.json` with all metrics.
- `predict_message()` — Takes a raw string, cleans it, vectorizes it, returns a prediction with confidence.

**`app.py`** — Streamlit web application:

- Loads all trained models from `.pkl` files
- Provides a text input where users type any SMS message
- Shows SPAM/HAM badge with confidence progress bar
- Displays color-coded word chips explaining which words pushed toward spam (red) or ham (green)
- Shows a horizontal bar chart of the top 10 most influential words
- Shows a bar chart comparing Accuracy and F1 across all five models
- Shows word clouds of spam vs ham vocabulary side by side
- Includes example message buttons for quick testing

One important implementation detail: the TF-IDF vectorizer is fitted only on the training data. If we had fitted it on all data before splitting, information from the test set would leak into the model, inflating the evaluation results.

---

## 8. Screenshots

**[Insert screenshot: Streamlit app — SPAM prediction with confidence bar and word chips]**

**[Insert screenshot: Streamlit app — HAM prediction]**

**[Insert screenshot: Streamlit app — model comparison bar chart]**

**[Insert screenshot: Streamlit app — word clouds spam vs ham]**

**[Insert screenshot: terminal output showing all 5 model metrics]**

**[Insert screenshot: ROC curves for all 5 models — roc_curves.png]**

**[Insert screenshot: confusion matrix for best model]**

*Note: All plot files (confusion_matrix_*.png, roc_curves.png) are generated automatically when running `python main.py`.*

---

## 9. Testing and Evaluation Results

### 9.1 Metrics Explanation

- **Accuracy** — percentage of all messages classified correctly. Misleading on imbalanced data.
- **Precision** — of all messages predicted as spam, how many actually were spam. High precision = few false alarms.
- **Recall** — of all actual spam messages, how many did the model catch. High recall = fewer spam messages getting through.
- **F1-score** — harmonic mean of precision and recall. Most useful single number for imbalanced problems.

### 9.2 Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Naive Bayes | ~97.1% | ~1.000 | ~0.876 | ~0.934 |
| Logistic Regression | ~97.8% | ~0.981 | ~0.930 | ~0.955 |
| SVM | ~98.2% | ~0.987 | ~0.940 | ~0.963 |
| Random Forest | ~97.4% | ~1.000 | ~0.893 | ~0.944 |
| XGBoost | ~97.6% | ~0.984 | ~0.912 | ~0.947 |

SVM came out on top by both accuracy and F1-score and was saved as the best model.

Naive Bayes and Random Forest had perfect (or near-perfect) precision — they almost never falsely flagged real messages as spam — but their recall was lower, meaning more spam slipped through. SVM achieved the best balance between catching spam and minimizing false alarms.

### 9.3 ROC Curve

The ROC curve plots true positive rate against false positive rate at different thresholds. All five models had AUC scores above 0.98, which shows they are all very good at separating spam from ham. The curves are plotted together for easy comparison in `roc_curves.png`.

### 9.4 Example Predictions

```
Message: "Congratulations! You've won a FREE iPhone. Click here now!"
Result: SPAM (97.3% confidence)

Message: "Hey, are we still meeting for lunch tomorrow?"
Result: HAM (not spam) (99.1% confidence)

Message: "URGENT: Your bank account has been suspended. Verify now."
Result: SPAM (94.8% confidence)

Message: "Can you send me the homework for tomorrow please"
Result: HAM (not spam) (98.6% confidence)
```

---

## 10. Difficulties and Solutions

**Problem 1 — Imbalanced dataset.**
The dataset has about 6.5× more ham messages than spam. We handled this by checking not just accuracy but also precision, recall, and F1. The models handled the imbalance well without oversampling, probably because spam messages have very distinctive vocabulary.

**Problem 2 — Text encoding error.**
Running `pd.read_csv()` threw a `UnicodeDecodeError` because some messages contained characters outside UTF-8. The file uses `latin-1` encoding. Adding `encoding='latin-1'` fixed this.

**Problem 3 — Slow text preprocessing.**
Cleaning 5,000+ messages was slower than expected. The stopwords set was being recreated inside the cleaning function on every call. Moving it to a module-level constant (`STOP_WORDS`) fixed the performance.

**Problem 4 — Data leakage.**
Early on, we fit the TF-IDF vectorizer on the full dataset before splitting. This caused test set vocabulary to "leak" into training, inflating the results. We corrected this by fitting TF-IDF only on training data and using `transform()` on the test set.

**Problem 5 — SVM predict_proba.**
`LinearSVC` does not support `predict_proba` by default, which is needed for ROC curves and the Streamlit confidence bar. We wrapped it with `CalibratedClassifierCV` which adds probability calibration without changing the underlying model.

**Problem 6 — Word explanation for tree-based models.**
For Logistic Regression and SVM, word-level explanations come directly from the model's coefficients. For Random Forest and XGBoost, there are no signed coefficients. We used `feature_importances_ × TF-IDF value` as an approximation, which highlights the most relevant words in the message even without sign information.

---

## 11. Conclusion

In this project we built a working spam message classifier using five machine learning models and an interactive Streamlit web application. All five models performed well on the SMS Spam Collection dataset, with accuracies above 97% and F1-scores ranging from 0.934 to 0.963. SVM achieved the highest F1-score and was saved as the final model.

The project covered a complete machine learning pipeline from raw data to a deployable web interface. We learned how important preprocessing is — a significant part of the work went into cleaning the text properly. We also learned about data leakage and why train/test split must happen before any fitting.

The Streamlit application makes the project significantly more interactive and useful for a demo: users can type any message and immediately see not just the classification but also which words in the message contributed to the decision.

One limitation is that the dataset is from 2012, so modern spam patterns may not be well represented. If we were to continue, we would try more recent datasets, experiment with word embeddings instead of TF-IDF, and possibly add a fine-tuned language model for comparison.

---

## 12. Links

**GitHub Repository:** [link to be added after submission]

**Demo Video:** [link to be added after recording]

---

*Report prepared by Beknur Nurmukhan, Amina Temesh, Iltifat Yerkinkyzy*
*Educational Practice — Summer 2025–2026 — Astana IT University (AITU)*
