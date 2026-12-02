import numpy as np
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from helpers import read_csv, evaluate_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def train_decision_tree(X, y, max_depth=None):
    """
    Trains a Decision Tree Classifier.

    Parameters:
    X (np.array): Feature matrix.
    y (np.array): Target vector.
    max_depth (int): Maximum depth of the tree. Default is None.

    Returns:
    DecisionTreeClassifier: Trained Decision Tree model.
    """

    model = DecisionTreeClassifier(max_depth=max_depth).fit(X, y)
    return model


def visualize_decision_boundary(X, y, model):
    """
    Visualizes the decision boundary of the Decision Tree model.

    Parameters:
    X (np.array): Feature matrix.
    y (np.array): Target vector.
    model (DecisionTreeClassifier): Trained Decision Tree model.
    """
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.Paired)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k", cmap=plt.cm.Paired)
    plt.xlabel("Feature1")
    plt.ylabel("Feature2")
    plt.title("Decision Tree Decision Boundary")
    plt.show()


if __name__ == "__main__":
    # Step 1: Generate synthetic dataset
    file_path = PROJECT_ROOT / "decision_tree.csv"

    # Step 2: Read the dataset
    data = read_csv(file_path)

    # Step 3: Prepare the data
    X = data[["Feature1", "Feature2"]].values
    y = data["Target"].values

    # Step 4: Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 5: Train the Decision Tree model
    model = train_decision_tree(X_train, y_train, max_depth=3)

    # Step 6: Evaluate the model
    y_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, y_pred)
    print("Model Evaluation Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.2f}")

    # Step 7: Visualize the decision boundary
    visualize_decision_boundary(X_test, y_test, model)
