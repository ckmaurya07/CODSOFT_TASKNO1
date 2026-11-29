
import kagglehub
import pandas as pd
import os
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def train_model():
    print("Downloading dataset...")
    path = kagglehub.dataset_download("jrobischon/wikipedia-movie-plots")

    csv_file = None
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".csv"):
                csv_file = os.path.join(root, file)
                break
        if csv_file:
            break

    if csv_file is None:
        raise FileNotFoundError("No CSV file was found in the downloaded dataset.")

    df = pd.read_csv(csv_file)
    df = df[["Plot", "Genre"]].dropna()
    df.columns = ["plot", "genre"]
    df["plot"] = df["plot"].apply(clean_text)
    df = df[
        (df["plot"] != "")
        & (df["genre"].astype(str).str.strip() != "")
    ].copy()
    df["genre"] = df["genre"].astype(str).apply(
        lambda x: x.split(",")[0].strip()
    )

    counts = df["genre"].value_counts()
    df = df[df["genre"].isin(counts[counts >= 5].index)]

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["genre"])
    X = df["plot"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2),
    )
    X_train = tfidf.fit_transform(X_train)
    X_test = tfidf.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return {
        "model": model,
        "tfidf": tfidf,
        "encoder": encoder,
        "accuracy": accuracy,
        "movie_count": len(df),
        "genre_count": df["genre"].nunique(),
    }

def predict_genre(plot, bundle):
    plot = clean_text(plot)
    features = bundle["tfidf"].transform([plot])
    prediction = bundle["model"].predict(features)
    return bundle["encoder"].inverse_transform(prediction)[0]

def predict_top_genres(plot, bundle, limit=5):
    plot = clean_text(plot)
    features = bundle["tfidf"].transform([plot])
    probabilities = bundle["model"].predict_proba(features)[0]
    top_indices = probabilities.argsort()[::-1][:limit]
    return [
        (
            bundle["encoder"].inverse_transform([index])[0],
            float(probabilities[index]),
        )
        for index in top_indices
    ]

def main():
    bundle = train_model()

    print("\nDataset summary:")
    print("Total movies:", bundle["movie_count"])
    print("Total genres:", bundle["genre_count"])
    print("\nModel training completed!")
    print("\nModel Accuracy:", round(bundle["accuracy"] * 100, 2), "%")

    new_plot = """
A young superhero fights dangerous villains
to save the world and protect innocent people.
"""
    print("\nMovie Plot:", new_plot)
    print("Predicted Genre:", predict_genre(new_plot, bundle))

if __name__ == "__main__":
    main()
