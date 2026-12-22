# TruthGuard - Fake News Classifier

**INFO 445 · AI Systems Project**

TruthGuard is a web app that reads a news article and says if the article
looks **REAL** or **FAKE**. It is a machine learning project: I train the
models on real news data, and the app uses the trained model to give the
answer.

There is **no API** in this version. The app does not call any website and
does not need any key. All the work happens on your computer with the files
in this folder.

---

## 1. What the app does

1. You paste a news article in the text box.
2. The app cleans the text with the same cleaning code that I used for the
   training data.
3. The TF-IDF vectorizer turns the words into numbers.
4. The trained model gives a label (**FAKE** or **REAL**) and a confidence.
5. The app shows:
   - the label and the confidence,
   - the two probabilities (fake and real),
   - the words that moved the model,
   - the closest articles from the training set,
   - a short warning that this is a study project, not a real fact-check.

The web page looks the same as the first version of the project: same
colors, same light and dark theme, same intro animation, same cards.

---

## 2. The data

I use the **ISOT Fake News dataset** from Kaggle:

- `data/raw/True.csv` - 21,417 real news articles (from Reuters)
- `data/raw/Fake.csv` - 23,481 fake news articles

Together: **44,898 articles**. The data has two columns that I use:
`title` and `text`.

If the two files are not in the folder, download the dataset from Kaggle
(search for "Fake and real news dataset") and put the two CSV files in
`data/raw/`. The file names must stay `True.csv` and `Fake.csv`.

---

## 3. Before you start

You need:

- Python 3.10 or newer (I used Python 3.12),
- about 1 GB of free disk space,
- 5 minutes for the training steps.

Open a terminal in the project folder (the folder that has this README).

---

## 4. Step by step

### Step 1 - Make a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

On macOS or Linux use `source .venv/bin/activate` instead.

### Step 2 - Install the packages

```powershell
pip install -r requirements.txt
```

This installs Streamlit, pandas, numpy, scikit-learn, joblib, matplotlib and
seaborn. It takes a few minutes the first time.

### Step 3 - Clean the data and split it

```powershell
python -m src.preprocess
```

This step:

- reads the two CSV files,
- removes the "(Reuters)" tag from the real articles,
- makes the text lowercase and removes links, HTML and punctuation,
- removes empty, short and duplicate articles,
- splits the data into 70% train, 15% validation and 15% test.

My run removed 9 short articles and 6,064 duplicates. The final data has
**38,825 articles**:

| Split      | Articles | Real  | Fake  |
| ---------- | -------- | ----- | ----- |
| Train      | 27,177   | 14,647 | 12,530 |
| Validation | 5,824    | 3,139 | 2,685 |
| Test       | 5,824    | 3,139 | 2,685 |

The script writes three files in `data/processed/`.

### Step 4 - Build the TF-IDF features

```powershell
python -m src.features
```

This step learns a vocabulary from the **train set only** (this stops data
leakage) and saves the vectorizer. My run kept **50,000 features** with
single words and word pairs, for example "president" and "white house".

### Step 5 - Train the models

```powershell
python -m src.train_classical
```

This step trains three classical models with a small grid search
(3-fold cross-validation):

| Model               | Best setting | Test accuracy |
| ------------------- | ------------ | ------------- |
| Naive Bayes         | alpha = 0.1  | 0.9586        |
| Logistic Regression | C = 10       | 0.9900        |
| Linear SVM          | C = 1        | 0.9923        |

The script saves the three models, the vectorizer, a small index of 6,000
training articles (for the "closest articles" panel) and
`models/model_info.json` (all the scores and the dataset sizes).

Training takes less than one minute on my laptop.

### Step 6 - Make the report and the charts

```powershell
python -m src.evaluate
```

This writes `reports/model_comparison.csv` and four pictures in
`reports/figures/`: one confusion matrix for each model and one bar chart
that compares them.

### Step 7 - Run the app

```powershell
streamlit run app/app.py
```

The browser opens at `http://localhost:8501`. If the port is busy, use:

```powershell
streamlit run app/app.py --server.port 8502
```

---

## 5. How to use the app

1. Choose a model in the sidebar (Logistic Regression is the default).
2. Paste a whole article in the text box, or pick an example in
   **Load an example article from the test set**.
3. Press **Check Article**.
4. Read the answer:
   - **FAKE** or **REAL** with the confidence,
   - the fake and real probability bars,
   - the words that pushed the answer (each word is marked FAKE or REAL),
   - the three closest training articles and their similarity score.

**Clear** empties the text box and the answer. **Top keywords to show** in
the sidebar changes how many words are shown (3 to 10).

---

## 6. Results

These numbers come from the test set (5,824 articles that the model never
saw during training):

| Model               | Accuracy | Precision | Recall | F1     |
| ------------------- | -------- | --------- | ------ | ------ |
| Naive Bayes         | 0.9586   | 0.9662    | 0.9567 | 0.9614 |
| Logistic Regression | 0.9900   | 0.9858    | 0.9959 | 0.9908 |
| Linear SVM          | 0.9923   | 0.9911    | 0.9946 | 0.9928 |

The Linear SVM is the best model. The Naive Bayes model is the fastest but
it is also the weakest.

---

## 7. How it works (short version)

```
raw CSV files
   -> preprocess.py   clean the text, remove duplicates, split 70/15/15
   -> features.py     TF-IDF: 50,000 words and word pairs
   -> train_classical.py  train NB, LR and SVM with a grid search
   -> evaluate.py     scores, confusion matrices, comparison chart
   -> predict.py      load the model, read one article, explain the answer
   -> app/app.py      the Streamlit page
```

**Why TF-IDF?** It turns text into numbers and gives a high weight to words
that are important in one article but rare in the others. It is fast and it
works very well on this dataset.

**Why three models?** To compare them. A simple model (Naive Bayes) is a
good baseline, and the two linear models are stronger.

**Where do the "words that moved the model" come from?** The linear models
have one weight per word. I multiply the weight by the TF-IDF value of each
word in your text. The biggest products are the words that pushed the
answer the most.

---

## 8. Tests I ran

- `python -m src.preprocess` -> 44,898 articles in, 38,825 after cleaning.
- `python -m src.train_classical` -> the three models trained, test scores
  saved in `models/model_info.json`.
- `python -m src.evaluate` -> four charts written.
- `python -m src.predict` -> a real sample gives REAL with 0.98
  confidence, a fake sample gives FAKE with 0.82 confidence.
- The app: I tested an empty text box, a very short text, a real example, a
  fake example and the three models. The page works in light and dark mode.

---

## 9. Limits (important)

- The model learns the **style** of the articles, not the truth. A real
  article written in a strange style can be called fake.
- The data is from **2016 and 2017** and it is mostly **US politics**. A
  story about sport, science or a new topic can get a wrong answer.
- The fake articles come from websites that wrote in a similar way, so the
  model can learn "this website style" instead of "this story is false".
- Accuracy near 99% on this test set does **not** mean 99% in the real
  world. The test set looks like the training data.
- This is a study project for INFO 445. It is not a fact-check. Always read
  the original article and check a trusted website.

---

## 10. The files

```
fake-news-classifier/
├── app/
│   └── app.py              the Streamlit page (design and result cards)
├── src/
│   ├── config.py           all paths and settings in one place
│   ├── preprocess.py       clean the text and split the data
│   ├── features.py         build the TF-IDF features
│   ├── train_classical.py  train Naive Bayes, Logistic Regression, SVM
│   ├── evaluate.py         scores, confusion matrices, charts
│   └── predict.py          load the model and predict one article
├── data/
│   ├── raw/                True.csv and Fake.csv (the original data)
│   └── processed/          train.csv, val.csv, test.csv, samples.json
├── models/                 the trained models and model_info.json
├── reports/                model_comparison.csv and the figures
├── .streamlit/config.toml  theme colors
├── requirements.txt        the Python packages
└── README.md               this file
```

---

## 11. Common problems

**"The trained model is not in the models folder yet."**
Run steps 3, 4 and 5 again, then reload the page.

**"FileNotFoundError: data/raw/True.csv"**
The two CSV files are not in `data/raw/`. Check the names and the folder.

**The port is already in use.**
Start the app with `--server.port 8502`.

**The text box answer is very slow the first time.**
The first prediction also loads the models from the disk. After that it is
fast (about 0.1 seconds).

---

## 12. What I learned and what I would do next

- Cleaning the data changed the result a lot. Removing the "(Reuters)" tag
  and the duplicates was very important.
- TF-IDF with a linear model is simple, fast and strong for this task.
- The model is very good on this dataset but it does not understand the
  meaning of a story. That is the big limit of a bag-of-words model.
- Next step: try DistilBERT (a small transformer). It reads the words in
  order and should be better on new topics. I planned it in the first
  version, but the classical models were enough for this project.

---

## 13. Note about the first version

The first version of this project used public APIs (news and fact-check
services). My instructor asked for the version with the raw data and the
trained models, so this folder is that version: **the same web page, the
same design, but all the answers come from my own models.** All the API
keys, the `.env` file and the API code are removed.
