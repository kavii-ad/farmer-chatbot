import os, sys, logging
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

DATA_PATH = "training_data.xlsx"
MODEL_PATH = "intent_model.pkl"

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Training file not found: {path}")
    try:
        df = pd.read_excel(path, header=0)
    except Exception:
        logging.error("Failed to read Excel file. If it's .xlsx, try installing openpyxl: pip install openpyxl")
        raise

    # Normalize column names and handle case where the first data row contains headers
    df.columns = [str(c).strip() for c in df.columns]
    required = {"question", "intent"}
    lower_cols = {c.lower() for c in df.columns}

    if not required.issubset(lower_cols):
        # If first row contains the header names, promote it
        first_row = df.iloc[0].astype(str).str.strip().tolist()
        if required.issubset({s.lower() for s in first_row}):
            logging.info("Detected header row in first Excel row; promoting it to column names")
            df.columns = first_row
            df = df.iloc[1:].reset_index(drop=True)
        else:
            detected = list(df.columns)
            logging.error("Missing required columns. Found columns: %s", detected)
            raise KeyError(f"Missing required column(s): {required - lower_cols}. Detected columns: {detected}")

    # Normalize final column names to lower-case
    df.columns = [c.lower() for c in df.columns]
    return df

def validate(df):
    required = {"question", "intent"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required column(s): {missing}")
    if df["question"].dropna().astype(str).str.strip().eq("").all():
        raise ValueError("No valid text found in 'question' column")

def main():
    try:
        data = load_data(DATA_PATH)
        validate(data)
        X = data["question"].astype(str)
        y = data["intent"]
        vectorizer = CountVectorizer()
        X_vectorized = vectorizer.fit_transform(X)
        model = MultinomialNB()
        model.fit(X_vectorized, y)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump((model, vectorizer), f)
    except KeyError as e:
        logging.error("Validation failed: %s", e)
        sys.exit(1)
    except Exception:
        logging.exception("Training failed")
        sys.exit(1)
    logging.info("✅ Intent model trained and saved successfully!")

if __name__ == "__main__":
    main()
