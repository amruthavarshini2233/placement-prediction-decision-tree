# Student Placement Prediction

A machine learning notebook that predicts whether a student will be placed based on academic and technical profile features using a Decision Tree Classifier.

## Overview

The project is implemented in [`mlproject.ipynb`](mlproject.ipynb) using `pandas` and `scikit-learn`. It creates a synthetic dataset of 30 students, trains a `DecisionTreeClassifier`, evaluates accuracy on a held-out test split, and runs inference on a new student profile.

## Dataset

The dataset is defined in-memory inside the notebook and contains 30 student records (`Roll_No` `101`–`130`):

| Column | Role | Description |
| --- | --- | --- |
| `Roll_No` | Identifier (excluded) | Student roll number (`101`–`130`) |
| `Name` | Identifier (excluded) | Student name |
| `CGPA` | Feature | Cumulative Grade Point Average (`6.5`–`9.4`) |
| `Skills` | Feature | Technical skills score/count (`1`–`9`) |
| `Projects` | Feature | Number of projects (`0`–`4`) |
| `Internships` | Feature | Number of internships (`0`–`2`) |
| `Certifications` | Feature | Number of certifications (`0`–`5`) |
| `DSA_Score` | Feature | Data Structures & Algorithms score (`22`–`95`) |
| `Placed` | Target | Placement outcome (`1` = Placed, `0` = Not Placed) |

## Workflow & Results

1. **Feature Selection**: Uses `CGPA`, `Skills`, `Projects`, `Internships`, `Certifications`, and `DSA_Score` as input features (`X`) and `Placed` as the target (`Y`).
2. **Train/Test Split**: Splits the 30 samples with `test_size=0.2` and `random_state=42` (24 training students, 6 testing students).
3. **Model Training**: Trains `DecisionTreeClassifier(random_state=42)`.
4. **Evaluation**: Achieves an accuracy of `0.8333` (~83.33%) on the 6-sample test set.
5. **Sample Prediction**: Predicts `NOT PLACED` (`0`) for a sample new student (`CGPA=8.5`, `Skills=0`, `Projects=0`, `Internships=0`, `Certifications=0`, `DSA_Score=22`).

## Requirements

- Python 3
- `pandas`
- `scikit-learn`
- Jupyter Notebook / JupyterLab or Google Colab

Install the Python dependencies with:

```bash
pip install pandas scikit-learn jupyter
```

## Running the Notebook

### Locally with Jupyter

```bash
jupyter notebook mlproject.ipynb
```

Run all cells in order to reproduce the training, evaluation, and sample prediction.

### Google Colab

Upload [`mlproject.ipynb`](mlproject.ipynb) to [Google Colab](https://colab.research.google.com/) and run all cells.
