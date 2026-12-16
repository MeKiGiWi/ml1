import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .metrics import regression_metrics
from .pipeline import RiskScoreModel
from .preprocessing import TARGET, load_test, load_train, split_features


def main():
    parser = argparse.ArgumentParser(description="Train the final lab1 RiskScore model")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("submission_final.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("metrics.json"))
    parser.add_argument("--skip-holdout", action="store_true")
    args = parser.parse_args()

    train = load_train(args.train)
    test = load_test(args.test)
    metrics = {}
    if not args.skip_holdout:
        development, holdout = train_test_split(train, test_size=0.2, random_state=42)
        with threadpool_limits(limits=1):
            holdout_model = RiskScoreModel().fit(
                split_features(development), development[TARGET].to_numpy(float)
            )
            prediction = holdout_model.predict(split_features(holdout))
        metrics["holdout"] = regression_metrics(holdout[TARGET].to_numpy(float), prediction)
        print(json.dumps(metrics["holdout"], indent=2))

    X = split_features(train)
    X_test = split_features(test)[X.columns]
    with threadpool_limits(limits=1):
        model = RiskScoreModel().fit(X, train[TARGET].to_numpy(float))
        prediction = model.predict(X_test)
    submission = pd.DataFrame({"ID": test["ID"].to_numpy(), TARGET: prediction})
    if len(prediction) != len(test) or not test["ID"].is_unique or not np.isfinite(prediction).all():
        raise ValueError("Invalid submission")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved {len(submission)} predictions to {args.output}")


if __name__ == "__main__":
    main()
