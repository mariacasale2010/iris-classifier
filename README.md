# Iris Classifier (Decision Tree)

## Overview

End-to-end machine learning example from the AI Fundamentals course. It builds a decision-tree classifier on the classic Iris dataset using scikit-learn: load the data, split it into training and test sets, train the tree, then evaluate it with accuracy and a confusion matrix.

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/iris-classifier.git
cd iris-classifier
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/train.py --test-size 0.2 --random-state 42
```

The script prints the accuracy and a classification report, then saves `outputs/confusion_matrix.png` and `outputs/model.joblib`. The `outputs/` folder is created automatically.

Optional settings: `--criterion {gini,entropy}`, `--max-depth N`, `--min-samples-split N`, `--min-samples-leaf N`, `--output-dir PATH`. Run `python src/train.py --help` for details.

To step through the workflow with explanations, open `notebooks/iris_model.ipynb` in Jupyter or VS Code and choose **Run All**.

## Results

With `--test-size 0.2 --random-state 42` the tree is trained on 120 flowers and tested on 30:

| Metric | Value |
|---|---|
| Accuracy | 1.000 (30 of 30 correct) |
| Tree depth / leaves | 6 / 10 |
| Most important feature | petal length (importance 0.906) |

![Confusion matrix](outputs/confusion_matrix.png)

Iris is a small, clean dataset and this is a single split, so the perfect score shows the method works here but is not a guarantee for new data. The notebook's final section explains the results in more detail.

## Project structure

```
iris-classifier/
├── data/                      # empty – Iris is loaded from scikit-learn
├── notebooks/
│   └── iris_model.ipynb       # walk-through notebook
├── src/
│   └── train.py               # reproducible CLI script
├── tests/
│   └── test_train.py          # basic pytest checks
├── outputs/                   # created automatically (model & figures)
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Tests

```bash
pytest
```

The tests check that accuracy is at least 0.9, that the split gives 120 training and 30 test rows, that the same random state gives the same result, and that the confusion matrix image is saved.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
