"""Train a decision tree on the Iris dataset and report how well it does.

Run from the project root, for example:
    python src/train.py --test-size 0.2 --random-state 42
"""
import argparse
from pathlib import Path

import joblib

import matplotlib

matplotlib.use("Agg")  # save figures without needing a screen
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train an Iris decision tree.")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="share of rows held back for testing (default 0.2)")
    parser.add_argument("--random-state", type=int, default=42,
                        help="seed so every run gives the same result (default 42)")
    parser.add_argument("--criterion", choices=["gini", "entropy"], default="gini",
                        help="how the tree measures a good split (default gini)")
    parser.add_argument("--max-depth", type=int, default=None,
                        help="limit on tree depth (default: no limit)")
    parser.add_argument("--min-samples-split", type=int, default=2,
                        help="smallest group the tree may split (default 2)")
    parser.add_argument("--min-samples-leaf", type=int, default=1,
                        help="smallest group allowed in a leaf (default 1)")
    parser.add_argument("--output-dir", default="outputs",
                        help="folder for the saved figure and model")
    return parser.parse_args(argv)


def train_and_evaluate(test_size=0.2, random_state=42, criterion="gini",
                       max_depth=None, min_samples_split=2, min_samples_leaf=1):
    """Load the data, train the model and return the results."""
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=test_size, random_state=random_state)

    model = DecisionTreeClassifier(
        criterion=criterion, max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf, random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return {
        "model": model,
        "class_names": iris.target_names,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": accuracy_score(y_test, y_pred),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def save_confusion_matrix(y_test, y_pred, class_names, output_dir="outputs"):
    """Draw the confusion matrix and save it as a PNG. Returns the file path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)  # create the folder if missing
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(cmap="Purples", colorbar=False)
    plt.title("Iris decision tree: confusion matrix")
    plt.tight_layout()
    path = out / "confusion_matrix.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def save_model(model, output_dir="outputs"):
    """Save the trained model so it can be reloaded later with joblib.load."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.joblib"
    joblib.dump(model, path)
    return path


def main(argv=None):
    args = parse_args(argv)
    r = train_and_evaluate(args.test_size, args.random_state, args.criterion,
                           args.max_depth, args.min_samples_split,
                           args.min_samples_leaf)
    model = r["model"]
    print(f"Training rows: {r['n_train']}  Test rows: {r['n_test']}")
    print(f"Tree depth: {model.get_depth()}  Leaves: {model.get_n_leaves()}")
    print(f"Accuracy: {r['accuracy']:.3f}")
    print()
    print(classification_report(r["y_test"], r["y_pred"],
                                target_names=r["class_names"], digits=3,
                                zero_division=0))
    path = save_confusion_matrix(r["y_test"], r["y_pred"], r["class_names"],
                                 args.output_dir)
    print(f"Confusion matrix saved to {path.as_posix()}")
    model_path = save_model(model, args.output_dir)
    print(f"Model saved to {model_path.as_posix()}")


if __name__ == "__main__":
    main()
