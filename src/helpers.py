import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def read_csv(file_path):
    """
    Reads a CSV file and returns its content as a pandas DataFrame.

    Parameters:
    file_path (str): Path to the CSV file.

    Returns:
    pd.DataFrame: Loaded data.
    """

    data = pd.read_csv(file_path)
    return data


def evaluate_model(y_true, y_pred):
    """
    Evaluates the model using various metrics.

    Parameters:
    y_true (np.array): True target values.
    y_pred (np.array): Predicted target values.

    Returns:
    dict: Evaluation metrics (accuracy, precision, recall, F1-score).
    """

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    return {"Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1-Score": f1}