"""Load and run an ONNX model with onnxruntime on CPU.

A payload that onnxruntime cannot load is not executed. This module does not
invent outputs for that case.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from channel_models.errors import ChannelError, InputError

MAX_INPUT_BYTES = 32 * 1024 * 1024


class OnnxModel:
    def __init__(self, path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        # Do not set optimized_model_filepath: that would write a second model file.
        try:
            self.session = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise ChannelError(f"onnxruntime could not load {path.name} as an ONNX model") from exc
        if "CPUExecutionProvider" not in self.session.get_providers():
            raise ChannelError("onnxruntime did not enable the CPU execution provider")
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ChannelError(
                f"ONNX model has {len(inputs)} inputs; this channel runs models with one input"
            )
        self.input_name = inputs[0].name
        self.n_features = _feature_count(inputs[0].shape)
        self.dtype = np.float64 if "double" in inputs[0].type else np.float32
        self.path = path

    def predict(self, rows: np.ndarray) -> list:
        if self.n_features is not None and rows.shape[1] != self.n_features:
            raise InputError(
                f"model expects {self.n_features} features per row, got {rows.shape[1]}"
            )
        matrix = np.ascontiguousarray(rows, dtype=self.dtype)
        try:
            output = self.session.run(None, {self.input_name: matrix})[0]
        except Exception as exc:
            raise ChannelError(f"onnxruntime failed while running {self.path.name}: {exc}") from exc
        return _json_values(np.asarray(output))


def inspect_onnx(path: Path) -> dict[str, object]:
    """Return whether `path` is a one-input ONNX model this channel can run."""
    try:
        model = OnnxModel(path)
    except ChannelError as exc:
        message = str(exc)
        if message.startswith("ONNX model has"):
            return {
                "runnable": False,
                "kind": "onnx",
                "model_format": None,
                "message": message + ". It was not executed.",
                "input_name": None,
                "n_features": None,
            }
        return {
            "runnable": False,
            "kind": describe_bytes(path.read_bytes()),
            "model_format": None,
            "message": (
                f"Payload {path.name!r} is not a runnable ONNX model ({describe_bytes(path.read_bytes())}, "
                f"{path.stat().st_size} bytes). This channel did not execute it."
            ),
            "input_name": None,
            "n_features": None,
        }
    return {
        "runnable": True,
        "kind": "onnx",
        "model_format": "onnx",
        "message": None,
        "input_name": model.input_name,
        "n_features": model.n_features,
    }


def parse_rows(raw: bytes) -> np.ndarray:
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError(f"input is {len(raw)} bytes; the limit is {MAX_INPUT_BYTES}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputError("input is not UTF-8 JSON") from exc
    try:
        import json

        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputError(f"input is not JSON: {exc.msg}") from exc
    if isinstance(document, dict) and "inputs" in document:
        rows = document["inputs"]
    elif isinstance(document, list):
        rows = document
    else:
        raise InputError('expected a JSON list of rows or {"inputs": [[...], ...]}')
    try:
        array = np.asarray(rows, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError("inputs must be numbers") from exc
    if array.dtype == object or not np.issubdtype(array.dtype, np.number):
        raise InputError("inputs must be a rectangular array of numbers")
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise InputError("inputs must contain at least one non-empty row")
    if not np.isfinite(array).all():
        raise InputError("inputs must be finite numbers")
    return array


def describe_bytes(data: bytes) -> str:
    if not data:
        return "empty"
    if data.startswith(b"PK\x03\x04"):
        return "zip"
    if b"\x00" in data:
        return "binary"
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return "binary"
    return "text"


def _feature_count(shape: object) -> int | None:
    if not isinstance(shape, (list, tuple)) or len(shape) < 2:
        return None
    dim = shape[1]
    if isinstance(dim, int) and dim > 0:
        return dim
    if isinstance(dim, str) and dim.isdigit() and int(dim) > 0:
        return int(dim)
    return None


def _json_values(array: np.ndarray) -> list:
    if array.ndim == 0:
        return [_scalar(array)]
    if array.ndim == 1:
        return [_scalar(item) for item in array]
    if array.ndim == 2:
        return [[_scalar(item) for item in row] for row in array]
    return array.tolist()


def _scalar(value: object) -> object:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return value
