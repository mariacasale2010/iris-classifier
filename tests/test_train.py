"""Basic checks for src/train.py. Run from the project root with: pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import save_confusion_matrix, train_and_evaluate  # noqa: E402


def test_accuracy_is_at_least_90_percent():
    result = train_and_evaluate(test_size=0.2, random_state=42)
    assert result["accuracy"] >= 0.9


def test_split_sizes():
    result = train_and_evaluate(test_size=0.2, random_state=42)
    assert result["n_train"] == 120
    assert result["n_test"] == 30


def test_same_seed_gives_same_result():
    first = train_and_evaluate(random_state=42)
    second = train_and_evaluate(random_state=42)
    assert first["accuracy"] == second["accuracy"]
    assert (first["y_pred"] == second["y_pred"]).all()


def test_confusion_matrix_is_saved(tmp_path):
    result = train_and_evaluate()
    path = save_confusion_matrix(result["y_test"], result["y_pred"],
                                 result["class_names"], output_dir=tmp_path)
    assert path.exists()
    assert path.name == "confusion_matrix.png"
