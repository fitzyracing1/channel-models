"""Train a real logistic regression and write it as an ONNX graph.

The graph is MatMul + Add + ArgMax over the fitted coefficients. It is not a
table of canned labels. Runtime inference does not import this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def export_logistic_regression(
    coef: np.ndarray,
    intercept: np.ndarray,
    out_path: Path,
    *,
    input_name: str = "features",
    doc: str = "",
) -> None:
    """Write argmax(X @ coef.T + intercept) as an ONNX model.

    `coef` uses the scikit-learn layout (n_classes, n_features). Values are
    stored as float64 initializers so scores match scikit-learn's float64
    decision function.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    weight = np.asarray(coef, dtype=np.float64).T
    bias = np.asarray(intercept, dtype=np.float64).reshape(-1)
    if weight.ndim != 2 or bias.shape != (weight.shape[1],):
        raise ValueError("coef must be (n_classes, n_features) and intercept (n_classes,)")
    n_features = weight.shape[0]
    output_name = "label"
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", [input_name, "W"], ["scores"]),
            helper.make_node("Add", ["scores", "b"], ["logits"]),
            helper.make_node("ArgMax", ["logits"], [output_name], axis=1, keepdims=0),
        ],
        "logistic_regression",
        [helper.make_tensor_value_info(input_name, TensorProto.DOUBLE, [None, n_features])],
        [helper.make_tensor_value_info(output_name, TensorProto.INT64, [None])],
        [
            numpy_helper.from_array(np.ascontiguousarray(weight), name="W"),
            numpy_helper.from_array(np.ascontiguousarray(bias), name="b"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    model.producer_name = "channel-models"
    if doc:
        model.doc_string = doc
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_path)


def train_iris_holdout(out_dir: Path, *, test_size: float = 0.25, random_state: int = 0) -> dict:
    """Fit LogisticRegression on scikit-learn's iris measurements and export it.

    The holdout rows are real iris records that were not used to fit the
    coefficients. `sklearn_predictions` is that same estimator's `predict`
    output, kept so a caller can compare it with ONNX Runtime.
    """
    import json

    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    iris = load_iris()
    features = np.asarray(iris.data, dtype=np.float64)
    labels = np.asarray(iris.target)
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    classifier = LogisticRegression(max_iter=500, solver="lbfgs", random_state=random_state)
    classifier.fit(train_x, train_y)
    if int(np.max(classifier.n_iter_)) >= 500:
        raise RuntimeError("logistic regression did not converge on the iris training split")
    expected = [int(value) for value in classifier.predict(test_x)]
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "iris_logreg.onnx"
    export_logistic_regression(
        classifier.coef_,
        classifier.intercept_,
        model_path,
        doc=(
            "Multinomial logistic regression fit by scikit-learn on the iris "
            "dataset (Fisher, 1936), 4 measurements per flower. The output is "
            "the argmax class index: 0 setosa, 1 versicolor, 2 virginica."
        ),
    )
    inputs = {"inputs": test_x.tolist()}
    (out_dir / "holdout_inputs.json").write_text(json.dumps(inputs) + "\n")
    (out_dir / "sklearn_predictions.json").write_text(json.dumps(expected) + "\n")
    accuracy = float(classifier.score(test_x, test_y))
    summary = {
        "dataset": "sklearn.datasets.load_iris",
        "estimator": "sklearn.linear_model.LogisticRegression",
        "solver": "lbfgs",
        "n_train": int(train_x.shape[0]),
        "n_holdout": int(test_x.shape[0]),
        "n_features": int(train_x.shape[1]),
        "holdout_accuracy": accuracy,
        "classes": [str(name) for name in iris.target_names],
        "random_state": random_state,
        "test_size": test_size,
        "stratify": True,
        "model": model_path.name,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {
        "model": model_path,
        "inputs": out_dir / "holdout_inputs.json",
        "sklearn_predictions": expected,
        "summary": summary,
        "holdout_labels": [int(value) for value in test_y],
    }
