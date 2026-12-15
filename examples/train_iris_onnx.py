#!/usr/bin/env python3
"""Train a logistic regression on the iris dataset and write an ONNX model.

The coefficients come from scikit-learn's fit on real iris measurements.
The ONNX file is the MatMul / Add / ArgMax graph of those coefficients.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from channel_models.export_onnx import train_iris_holdout


def main() -> None:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} OUT_DIR", file=sys.stderr)
        raise SystemExit(2)
    result = train_iris_holdout(Path(sys.argv[1]))
    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {result['model']}")


if __name__ == "__main__":
    main()
