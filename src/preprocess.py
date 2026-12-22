"""Clean the raw ISOT data and split it into train, validation and test.

Steps: load the two CSV files, clean the text, remove duplicates, split.
"""

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED,
    FAKE_CSV,
    MIN_ARTICLE_LENGTH,
    RANDOM_SEED,
    TEST_CSV,
    TEST_SIZE,
    TRAIN_CSV,
    TRUE_CSV,
    VAL_CSV,
    VAL_SIZE,
)


def load_raw_data() -> pd.DataFrame:
    """Load True.csv and Fake.csv and add the label column.

    Real articles get label 1, fake articles get label 0.
    """
    # The original files are UTF-8. If a copy is saved in another encoding,
    # latin-1 also works and never crashes.
    try:
        true_df = pd.read_csv(TRUE_CSV, encoding="utf-8")
        fake_df = pd.read_csv(FAKE_CSV, encoding="utf-8")
    except UnicodeDecodeError:
        true_df = pd.read_csv(TRUE_CSV, encoding="latin-1")
        fake_df = pd.read_csv(FAKE_CSV, encoding="latin-1")

    true_df["label"] = 1
    fake_df["label"] = 0

    true_df = true_df[["title", "text", "label"]]
    fake_df = fake_df[["title", "text", "label"]]

    print(f"Loaded real articles: {len(true_df)}")
    print(f"Loaded fake articles: {len(fake_df)}")

    return pd.concat([true_df, fake_df], ignore_index=True)


def remove_reuters_tag(text: str) -> str:
    """Remove the "(Reuters)" start from real articles.

    Real articles begin like "WASHINGTON (Reuters) - The president said ...".
    The model must not learn the word Reuters, so we remove this part.
    """
    text = re.sub(r"^[A-Z][A-Za-z .,'-]*\(Reuters\)\s*-\s*", "", text)
    text = re.sub(r"\(Reuters\)", " ", text)
    return text


def clean_text(text: str) -> str:
    """Clean one article: lowercase, no links, no HTML, letters only.

    Stop words are not removed here, TF-IDF removes them later.
    """
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_content(title: str, text: str) -> str:
    """Join the title and the body in the same way that training does."""
    joined = str(title or "") + " " + str(text or "")
    return clean_text(remove_reuters_tag(joined))


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean every row and drop empty rows and duplicates."""
    df = df.copy()
    df["content"] = [build_content(t, b) for t, b in zip(df["title"], df["text"])]

    before = len(df)
    df = df[df["content"].str.len() >= MIN_ARTICLE_LENGTH]
    print(f"Removed {before - len(df)} empty or short articles")

    before = len(df)
    df = df.drop_duplicates(subset=["content", "label"])
    print(f"Removed {before - len(df)} duplicate articles")

    df = df[["content", "label"]].reset_index(drop=True)
    print(f"Final size: {len(df)} articles")
    return df


def split_data(df: pd.DataFrame) -> None:
    """Split 70/15/15 with stratification and save three CSV files."""
    train_df, rest_df = train_test_split(
        df,
        test_size=(TEST_SIZE + VAL_SIZE),
        random_state=RANDOM_SEED,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        rest_df,
        test_size=0.5,
        random_state=RANDOM_SEED,
        stratify=rest_df["label"],
    )

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_CSV, index=False)
    val_df.to_csv(VAL_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)

    for name, split in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
    ]:
        counts = split["label"].value_counts().to_dict()
        print(f"{name}: {len(split)} articles, real={counts.get(1, 0)}, fake={counts.get(0, 0)}")


def main() -> None:
    """Run the whole cleaning and splitting step."""
    df = load_raw_data()
    df = clean_dataframe(df)
    split_data(df)


if __name__ == "__main__":
    main()
