# Demo Video Script
## Spam Message Classification — 5-Minute Presentation
### Educational Practice, Summer 2025–2026

**Team:** Beknur Nurmukhan, Amina Temesh, Iltifat Yerkinkyzy

---

> **Recording notes:**
> - Screen recording + voiceover recommended
> - Captions shown in `[brackets]` for text-only sections
> - Timestamps are approximate targets, not hard cuts
> - Speak at a normal pace, no need to rush

---

## PART 1 — GitHub Repository Overview
**Speaker: Beknur | Duration: ~30 seconds**
**[Screen: GitHub repository page]**

---

**Beknur (voiceover):**

"Hey everyone. So this is our project for educational practice — spam message classification using machine learning.

Here's our GitHub repository. You can see we have `main.py` — the full training pipeline — and `app.py` which is our Streamlit web application. There's also a `requirements.txt` and a `README` that explains how to run everything.

The repo is clean — after you run the training script it generates model files and plots, but those aren't committed since they're regenerated from code.

Let's run the project and see what happens."

---

## PART 2 — Running the Training Pipeline
**Speaker: Amina | Duration: ~1 minute 30 seconds**
**[Screen: terminal, running `python main.py`]**

---

**Amina (voiceover):**

"Alright, let me run the training pipeline.

`python main.py`

[*pause while terminal outputs*]

So the first thing it does is load the SMS Spam Collection dataset — 5,574 messages from Kaggle. Then it removes duplicates — there were 403 of them — and prints the class distribution. You can see there's way more ham messages than spam, about 87% to 13%.

[*terminal shows class counts*]

Now it's cleaning the text: lowercase, remove punctuation, strip out stopwords. Then TF-IDF turns everything into numbers — 5,000 features per message.

[*terminal shows: 'Train size: (4135, 5000), Test size: (1034, 5000)'*]

Now it trains all five models: Naive Bayes, Logistic Regression, SVM, Random Forest, and XGBoost.

[*terminal shows training messages*]

And here are the evaluation results for each one."

---

**[Screen: Terminal showing metric printout for all 5 models]**

**Amina (voiceover, continued):**

"You can see the full classification report for each model. SVM came out on top with about 98.2% accuracy and the highest F1-score. Naive Bayes was the fastest to train and still hit 97%. All five are doing well.

Then at the end the script tests a few example messages — just to confirm it works on real input."

**[Screen: Prediction output section in terminal]**

```
Message : "Congratulations! You've won a FREE iPhone. Click here now!"
Result  : SPAM  (97.3% confidence)

Message : "Hey, are we still meeting for lunch tomorrow?"
Result  : HAM (not spam)  (99.1% confidence)
```

**Amina:**

"Yeah, it catches the obvious ones confidently. The script also saved all five models as .pkl files and a JSON file with the comparison metrics — the web app uses those."

---

## PART 3 — Streamlit Web Application
**Speaker: Amina | Duration: ~1 minute 30 seconds**
**[Screen: browser showing Streamlit app at localhost:8501]**

---

**Amina (voiceover):**

"Now let me show the web app. You launch it with `streamlit run app.py` and it opens in the browser.

[*browser opens*]

So the left side is the classifier. I can type any message here — let me try a spam one.

[*types: 'Congratulations! You've won a FREE iPhone. Click here now!'*]

I'll select SVM as the model and click Analyze.

[*clicks Analyze*]

There we go — SPAM, 97.3% confidence. And look at the word chips below — 'free', 'won', 'congratulations' — those are highlighted in red because they push toward spam. Green chips would push toward ham. Then the bar chart shows the exact influence score for each word. This is the word-level explanation of why the model made this decision.

[*type a ham message*]

Let me try a normal message: 'Can you send me the homework for tomorrow please'

[*clicks Analyze*]

HAM, 98.6% confidence. All the chips are green.

Now look on the right side — that's the model comparison chart. It shows Accuracy and F1 for all five models side by side. SVM wins. You can also expand the full results table.

And at the bottom — scroll down — there are word clouds. The left one shows the most common words in spam messages, the right one shows ham. You can immediately see the patterns: spam messages are full of words like 'free', 'win', 'call', 'prize'. Ham messages are normal conversation — 'ok', 'go', 'time', 'home'.

These example buttons here let you quickly test pre-loaded messages."

---

## PART 4 — Model Results
**Speaker: Beknur | Duration: ~45 seconds**
**[Screen: confusion matrix PNG, then roc_curves.png]**

---

**Beknur (voiceover):**

"Let me also show the visual results from the training script.

[*open confusion_matrix_svm.png*]

This is the confusion matrix for SVM. The diagonal is correct predictions. You can see 9 spam messages slipped through as ham — that's the false negatives. And only 2 ham messages were wrongly flagged as spam — basically no false alarms.

[*switch to roc_curves.png*]

Here's the ROC curve for all five models on the same graph. All of them are in the top-left corner — AUC above 0.98 for every model. They're all excellent.

The summary table:

```
Model                  Accuracy   F1-score
Naive Bayes             97.1%       0.934
Logistic Regression     97.8%       0.955
SVM                     98.2%       0.963   ← best
Random Forest           97.4%       0.944
XGBoost                 97.6%       0.947
```"

---

## PART 5 — Team Contributions
**Speaker: Iltifat | Duration: ~30 seconds**
**[Screen: contribution table from the report]**

---

**Iltifat (voiceover):**

"Quick overview of who did what.

Beknur did the largest part — the full data pipeline, training all five models, and writing the evaluation code. Also fixed several tricky bugs like data leakage and the SVM probability issue.

Amina handled the ML side — selecting the five models, tuning them, generating all the visualizations and metrics.

And I built the Streamlit web application — the entire frontend: the prediction UI, word chips, model comparison chart, word clouds. Also wrote the report and README.

The split was roughly 45%, 30%, 25%."

---

## PART 6 — Conclusion
**Speaker: Iltifat | Duration: ~20 seconds**
**[Screen: README or a simple closing slide]**

---

**Iltifat (voiceover):**

"To wrap up — we built a spam classifier that gets 97–98% accuracy across five different models, with an interactive web app to demo it live. SVM came out on top, but all five models worked well.

The main things we learned: preprocessing matters a lot, accuracy alone is misleading on imbalanced data, and having an interactive demo makes the results much clearer than just terminal output.

GitHub and video links are in the description. Thanks for watching."

**[Screen: fade to GitHub repo link and team names]**

```
GitHub: [repository link]
Team: Beknur Nurmukhan · Amina Temesh · Iltifat Yerkinkyzy
Educational Practice — Summer 2025–2026 — AITU
```

---

> **Total estimated time: ~5 minutes**
> - Part 1 — GitHub repo: 0:00 – 0:30
> - Part 2 — Training pipeline: 0:30 – 2:00
> - Part 3 — Streamlit app: 2:00 – 3:30
> - Part 4 — Model results: 3:30 – 4:15
> - Part 5 — Contributions: 4:15 – 4:45
> - Part 6 — Conclusion: 4:45 – 5:00
