"""Feature reference for sentiment using the same frozen posts."""
import argparse
from pathlib import Path

from .data import read_lines, save_json, write_lines
from .metrics import evaluate_sentiment
from .train import validate_split

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/prepared_final_aug"))
    p.add_argument("--output", type=Path, default=Path("runs/tfidf"))
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    args = p.parse_args()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    validate_split(args.data, ("train.jsonl", f"{args.split}.jsonl"))
    def rows(split):
        return [r for r in read_lines(args.data / f"{split}.jsonl") if r["sentiment"] is not None]
    train, evaluation = rows("train"), rows(args.split)
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=500, random_state=42))
    def words(row):
        return " ".join(t["surface"] for t in row["tokens"])
    model.fit([words(r) for r in train], [r["sentiment"] for r in train])
    for row, prediction in zip(evaluation, model.predict([words(r) for r in evaluation]), strict=True):
        row["sentiment_prediction"] = str(prediction)
    output = args.output / args.split
    output.mkdir(parents=True, exist_ok=True)
    write_lines(output / "sentiment_predictions.jsonl", evaluation)
    save_json(output / "metrics.json", dict(spec={"architecture": "tfidf_logistic"}, split=args.split,
              metrics={"sentiment": evaluate_sentiment(evaluation)}, normalization=None))

if __name__ == "__main__":
    main()
