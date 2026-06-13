# Educational Practice Mini-Project

## Team Information

Academic group: SE-2308 (or your group)

Team name: AIK

Project track: Machine Learning

Project topic: Spam Message Classification

## Team Members

| No. | Full Name | Role / Contribution |
|---|---|---|
| 1 | Beknur Nurmukhan | Lead Developer — data pipeline, 5 ML models, full training pipeline (45%) |
| 2 | Amina Temesh | ML Engineer — model selection, tuning, evaluation, visualizations (30%) |
| 3 | Iltifat Yerkinkyzy | Frontend Developer — Streamlit web app, UI/UX, report, README (25%) |

## Project Description

A spam message classifier that predicts whether an SMS is **spam** or **ham** (legitimate message).
We trained and compared 5 models — Naive Bayes, Logistic Regression, SVM, Random Forest, XGBoost —
and built an interactive Streamlit web app with live predictions and word-level explanations.

Dataset: [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) — 5,574 SMS messages.

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Download the dataset**

Download `spam.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place it in the project root folder.

**3. Train the models**
```bash
python src/main.py
```

**4. Launch the web app**
```bash
streamlit run src/app.py
```

Opens at `http://localhost:8501`

## Project Structure

```
├── src/
│   ├── main.py          # entry point
│   ├── pipeline.py      # training pipeline (5 models)
│   └── app.py           # Streamlit web application
├── report/
│   └── REPORT_TEMPLATE.md  # full project report
├── tests/
│   └── test_structure.py   # structure tests
├── requirements.txt
└── README.md
```

## Demo Video

Paste demo video link here.

## Report

The final report is in `report/REPORT_TEMPLATE.md` and submitted on Moodle as PDF.
