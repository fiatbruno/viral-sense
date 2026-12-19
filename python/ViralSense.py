"""ViralSense: tweet engagement exploration and high-reach prediction.

Converted from the original Jupyter/Colab notebook.

Install dependencies before running:
    python -m pip install pandas numpy matplotlib datasets langdetect vaderSentiment scikit-learn

Run:
    python ViralSense.py

The data is streamed from Hugging Face. Close each Matplotlib plot
window to continue execution. Cell boundaries are retained for IDEs
that support Python cell markers.
"""

# %% [Cell 1]
# Notebook install command: python -m pip install datasets

# %% [Cell 2]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from itertools import islice

DATASET_NAME = "SinclairSchneider/tweets_sample_2026"
SAMPLE_SIZE = 200_000

stream = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

stream = stream.shuffle(seed=42, buffer_size=10_000)

raw_data = pd.DataFrame(list(islice(stream, SAMPLE_SIZE)))

print("Raw sample size:", raw_data.shape)
print("Raw column names:", raw_data.columns.tolist())
print(raw_data[["text", "date", "retweets", "quotes", "likes"]].head())

# %% [Cell 3]
data = raw_data.rename(columns={
    "comments": "replies_count",
    "retweets": "retweets_count",
    "quotes": "likes_count",   # quotes was mislabeled in the og dataset
    "likes": "views_count"     # same happened to likes
}).copy()

needed = ["text", "date", "views_count", "likes_count", "retweets_count"]
missing_columns = [col for col in needed if col not in data.columns]
if missing_columns:
    raise KeyError(f"Required columns missing: {missing_columns}")

print("Dataset size:", data.shape)
print("Column names:", data.columns.tolist())
print(data[needed].head())

# %% [Cell 4]
metrics = ["views_count", "likes_count", "retweets_count"]

data[metrics] = data[metrics].apply(pd.to_numeric, errors="coerce")

print("Engagement summary:")
print(data[metrics].describe(percentiles=[0.50, 0.90, 0.95, 0.99]))

print("\nPercentage of zero counts (among non-missing observations):")
zero_pct = (data[metrics].eq(0).sum() / data[metrics].notna().sum() * 100)
print(zero_pct.round(2))

print("\nMissing engagement values:")
print(data[metrics].isna().sum())

# %% [Cell 5]
for column, label in [
    ("views_count", "Views"),
    ("likes_count", "Likes"),
    ("retweets_count", "Retweets")
]:
    values = data[column].dropna()
    values = values[values >= 0]

    plt.figure(figsize=(9, 4))
    plt.hist(np.log1p(values), bins=50, edgecolor="black")
    plt.title(f"{label} Distribution (Log Scale)")
    plt.xlabel(f"log(1 + {label})")
    plt.ylabel("Number of X posts")
    plt.show()

# %% [Cell 6]
data["posted_at"] = pd.to_datetime(data["date"], errors="coerce", utc=True)

print("Missing values in essential fields:")
print(data[["text", "date", "posted_at"] + metrics].isna().sum())

print("\nDuplicate tweet IDs:", data["id"].duplicated().sum() if "id" in data else "ID unavailable")

print("\nDate range:")
print("Earliest:", data["posted_at"].min())
print("Latest:", data["posted_at"].max())

if "is-retweet" in data.columns:
    print("\nRetweet/repost rows:", data["is-retweet"].fillna(False).sum())
if "replying-to" in data.columns:
    reply_count = data["replying-to"].map(lambda x: isinstance(x, list) and len(x) > 0).sum()
    print("Reply rows (based on replying-to):", reply_count)

monthly_counts = data["posted_at"].dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
print("\nPosts by publication month:")
print(monthly_counts.tail(18))

monthly_counts.tail(18).plot(kind="bar", figsize=(10, 4))
plt.xlabel("Publication month")
plt.ylabel("Number of sampled posts")
plt.title("Date Coverage in the Exploratory Sample")
plt.tight_layout()
plt.show()

# %% [Cell 7]
# Notebook install command: python -m pip install langdetect

import pandas as pd
from langdetect import detect, DetectorFactory, LangDetectException

DetectorFactory.seed = 42

clean = data.copy()
original_size = len(clean)

clean["posted_at"] = pd.to_datetime(
    clean["date"], errors="coerce", utc=True
)

clean = clean.dropna(
    subset=["text", "posted_at", "views_count"]
)
clean = clean[clean["views_count"] >= 0]

clean = clean[clean["is-retweet"] == False]

def is_reply(value):
    return isinstance(value, (list, tuple)) and len(value) > 0

clean = clean[~clean["replying-to"].apply(is_reply)]

clean = clean[
    (clean["posted_at"] >= "2026-01-01") &
    (clean["posted_at"] < "2026-07-01")
].copy()

clean["text"] = clean["text"].astype(str).str.strip()
clean = clean[clean["text"].str.len() >= 20].copy()

# 6. Detect language
def get_language(text):
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"

clean["language"] = clean["text"].apply(get_language)
clean = clean[clean["language"] == "en"].copy()

clean = clean.drop_duplicates(subset="id")
clean = clean.drop_duplicates(subset="text")

print("Original posts:", original_size)
print("Clean posts:", len(clean))
print("Removed:", original_size - len(clean))

print(clean[[
    "text", "posted_at", "views_count", "language"
]].head())

# %% [Cell 8]
term_stats = clean.groupby("search_term").agg(
    posts=("id", "count"),
    median_views=("views_count", "median")
)

term_stats["percentage"] = (
    term_stats["posts"] / len(clean) * 100
)

term_stats = term_stats.sort_values(
    "posts", ascending=False
)

print(term_stats.head(15).round(2))

top_5_share = (
    term_stats["posts"].head(5).sum()
    / len(clean) * 100
)

print("Top 5 search terms share:",
      round(top_5_share, 2), "%")

print(clean["views_count"].describe(
    percentiles=[0.50, 0.90, 0.95, 0.99]
))

# %% [Cell 9]
clean["month"] = clean["posted_at"].dt.strftime("%Y-%m")

monthly = clean.groupby("month").agg(
    posts=("id", "count"),
    median_views=("views_count", "median")
)

print("Posts and views by month:")
print(monthly)

print("\nMost common search terms:")
print(clean["search_term"].value_counts().head(10))

print("\nUnique search terms:")
print(clean["search_term"].nunique())

top_share = (
    clean["search_term"].value_counts().iloc[0]
    / len(clean) * 100
)

print("Largest search term share:", round(top_share, 2), "%")

monthly["posts"].plot(kind="bar", figsize=(9, 4))
plt.ylabel("Number of posts")
plt.title("Cleaned Dataset: Posts by Month")
plt.show()

# %% [Cell 10]
clean = clean.sort_values("posted_at").reset_index(drop=True)

n = len(clean)

train = clean.iloc[:int(n * 0.6)].copy()
validation = clean.iloc[
    int(n * 0.6):int(n * 0.8)
].copy()
test = clean.iloc[int(n * 0.8):].copy()

threshold = train["views_count"].quantile(0.95)

for subset in [train, validation, test]:
    subset["high_reach"] = (
        subset["views_count"] > threshold
    ).astype(int)

print("High-reach threshold:", threshold)

for name, subset in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    print(
        name,
        "Rows:", len(subset),
        "High-reach %:",
        round(subset["high_reach"].mean() * 100, 2)
    )

# %% [Cell 11]
# Notebook install command: python -m pip install vaderSentiment

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

def extract_features(df):
    df = df.copy()
    text = df["text"].fillna("").astype(str)

    df["sentiment"] = text.apply(
        lambda t: analyzer.polarity_scores(t)["compound"]
    )

    df["mood_0_5"] = (
        (df["sentiment"] + 1) * 2.5
    ).round().astype(int)

    df["tweet_length"] = text.str.len()
    df["word_count"] = text.str.split().str.len()
    df["hashtags"] = text.str.count(r"#\w+")
    df["mentions"] = text.str.count(r"@\w+")
    df["questions"] = text.str.count(r"\?")
    df["exclamations"] = text.str.count("!")

    return df


train = extract_features(train)
validation = extract_features(validation)
test = extract_features(test)

feature_cols = [
    "sentiment",
    "tweet_length",
    "word_count",
    "hashtags",
    "mentions",
    "questions",
    "exclamations"
]

print(train[
    feature_cols + ["views_count", "high_reach"]
].head())

print("Missing feature values:")
print(train[feature_cols].isna().sum())

# %% [Cell 12]
mood_results = train.groupby("mood_0_5")["high_reach"].agg(
    ["count", "mean"]
)

print(mood_results)

plt.figure(figsize=(8, 5))

plt.bar(
    mood_results.index,
    mood_results["mean"] * 100
)

plt.xlabel("Mood Score (0 = Negative, 5 = Positive)")
plt.ylabel("High-Reach Rate (%)")
plt.title("Tweet Sentiment vs High Reach")
plt.show()

# %% [Cell 13]
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

models = {
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Naive Bayes": GaussianNB(),

    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=15)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Neural Network": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32,),
            max_iter=300,
            random_state=42
        )
    )
}

X_train = train[feature_cols]
y_train = train["high_reach"]

X_val = validation[feature_cols]
y_val = validation["high_reach"]

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        )
    })

scores = pd.DataFrame(results)

scores = scores.sort_values(
    by="F1", ascending=False
)

print(scores.round(4))

# %% [Cell 14]
plt.figure(figsize=(10, 5))

plt.bar(scores["Model"], scores["F1"])

plt.xlabel("Machine Learning Algorithm")
plt.ylabel("F1 Score")
plt.title("ViralSense: Model Performance Comparison")

plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# %% [Cell 15]
from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone
from sklearn.metrics import (
    precision_score, recall_score, f1_score
)

tscv = TimeSeriesSplit(n_splits=5)

cv_results = []

for name, model in models.items():

    for fold, (train_idx, val_idx) in enumerate(
        tscv.split(train), start=1
    ):
        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]

        fold_threshold = fold_train[
            "views_count"
        ].quantile(0.95)

        X_fold_train = fold_train[feature_cols]
        X_fold_val = fold_val[feature_cols]

        y_fold_train = (
            fold_train["views_count"] > fold_threshold
        ).astype(int)

        y_fold_val = (
            fold_val["views_count"] > fold_threshold
        ).astype(int)

        classifier = clone(model)
        classifier.fit(X_fold_train, y_fold_train)

        predictions = classifier.predict(X_fold_val)

        cv_results.append({
            "Model": name,
            "Fold": fold,
            "Precision": precision_score(
                y_fold_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_fold_val, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_fold_val, predictions, zero_division=0
            )
        })

cv_scores = pd.DataFrame(cv_results)

cv_summary = cv_scores.groupby("Model")[
    ["Precision", "Recall", "F1"]
].mean().sort_values("F1", ascending=False)

print(cv_summary.round(4))

# %% [Cell 16]
from sklearn.metrics import ConfusionMatrixDisplay

rf = models["Random Forest"]

ConfusionMatrixDisplay.from_estimator(
    rf,
    validation[feature_cols],
    validation["high_reach"],
    display_labels=["Normal", "High Reach"],
    cmap="Blues"
)

plt.title("Random Forest Confusion Matrix")
plt.show()

# %% [Cell 17]
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score
)

text_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        min_df=5,
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000
    ))
])

preprocessor = ColumnTransformer([
    ("text", TfidfVectorizer(
        max_features=5000,
        min_df=5,
        stop_words="english"
    ), "text"),

    ("numeric", StandardScaler(), feature_cols)
])

combined_model = Pipeline([
    ("features", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000
    ))
])

new_models = {
    "TF-IDF Only": (
        text_model, train["text"], validation["text"]
    ),
    "TF-IDF + Numeric": (
        combined_model,
        train[["text"] + feature_cols],
        validation[["text"] + feature_cols]
    )
}

new_results = []

for name, (model, X_train, X_val) in new_models.items():

    model.fit(X_train, train["high_reach"])

    predictions = model.predict(X_val)

    new_results.append({
        "Model": name,
        "Precision": precision_score(
            validation["high_reach"], predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            validation["high_reach"], predictions,
            zero_division=0
        ),
        "F1": f1_score(
            validation["high_reach"], predictions,
            zero_division=0
        )
    })

print(pd.DataFrame(new_results).round(4))

# %% [Cell 18]
old_scores = scores[[
    "Model", "Precision", "Recall", "F1"
]]

new_scores = pd.DataFrame(new_results)

comparison = pd.concat(
    [old_scores, new_scores],
    ignore_index=True
).sort_values("F1", ascending=False)

print(comparison.round(4))

plt.figure(figsize=(10, 5))
plt.barh(comparison["Model"], comparison["F1"])
plt.xlabel("Validation F1 Score")
plt.title("ViralSense: Basic Features vs TF-IDF")
plt.tight_layout()
plt.show()

# %% [Cell 19]
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.base import clone

candidates = {
    "Random Forest": (
        models["Random Forest"],
        feature_cols
    ),
    "TF-IDF + Numeric": (
        combined_model,
        ["text"] + feature_cols
    )
}

tuning_results = []

for name, (model, columns) in candidates.items():

    classifier = clone(model)
    classifier.fit(
        train[columns], train["high_reach"]
    )

    probabilities = classifier.predict_proba(
        validation[columns]
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        validation["high_reach"], probabilities
    )

    f1 = (
        2 * precision[:-1] * recall[:-1] /
        (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1)
    best_threshold = thresholds[best_index]

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    tuning_results.append({
        "Model": name,
        "Threshold": best_threshold,
        "Precision": precision_score(
            validation["high_reach"], predictions
        ),
        "Recall": recall_score(
            validation["high_reach"], predictions
        ),
        "F1": f1_score(
            validation["high_reach"], predictions
        ),
        "Average Precision": average_precision_score(
            validation["high_reach"], probabilities
        )
    })

tuned_scores = pd.DataFrame(tuning_results)
tuned_scores = tuned_scores.sort_values(
    "F1", ascending=False
)

print(tuned_scores.round(4))

print(
    "High-reach prevalence:",
    round(validation["high_reach"].mean(), 4)
)

# %% [Cell 20]
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    average_precision_score
)

best_name = tuned_scores.iloc[0]["Model"]
best_threshold = tuned_scores.iloc[0]["Threshold"]

model, columns = candidates[best_name]

train_val = pd.concat([train, validation])

final_model = clone(model)
final_model.fit(
    train_val[columns],
    train_val["high_reach"]
)

test_scores = final_model.predict_proba(
    test[columns]
)[:, 1]

test_predictions = (
    test_scores >= best_threshold
).astype(int)

print("Best model:", best_name)
print("Decision threshold:", round(best_threshold, 4))

print("\nFinal Test Results:")
print(classification_report(
    test["high_reach"],
    test_predictions,
    zero_division=0
))

print(
    "Test Average Precision:",
    round(average_precision_score(
        test["high_reach"], test_scores
    ), 4)
)

ConfusionMatrixDisplay.from_predictions(
    test["high_reach"],
    test_predictions,
    display_labels=["Normal", "High Reach"]
)

plt.title("ViralSense: Final Test Confusion Matrix")
plt.show()

# %% [Cell 21]
new_tweet = """
AI is changing the future of education!
Here are 5 tools every student should know about.
"""

new_post = pd.DataFrame({"text": [new_tweet]})

new_post = extract_features(new_post)

X_new = new_post[columns]

score = final_model.predict_proba(X_new)[0, 1]

prediction = int(score >= best_threshold)

print("Model score:", round(score, 4))
print("Decision threshold:", round(best_threshold, 4))

if prediction == 1:
    print("Prediction: HIGH REACH")
else:
    print("Prediction: NORMAL REACH")
