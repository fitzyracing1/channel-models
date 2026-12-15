import os
from pathlib import Path

import pytest

from channel_models.export_onnx import train_iris_holdout
from tests.support import build_seed, make_key


@pytest.fixture(scope="session")
def deor_root() -> Path:
    root = Path(os.environ.get("DEOR_ROOT", "/agent/repos/deor"))
    if not (root / "src" / "deor" / "builder.py").is_file():
        pytest.fail(f"DEOR_ROOT={root} is not a checkout of fitzyracing1/deor")
    return root


@pytest.fixture(scope="session")
def iris_bundle(deor_root: Path, tmp_path_factory: pytest.TempPathFactory) -> dict:
    work = tmp_path_factory.mktemp("iris")
    trained = train_iris_holdout(work / "train")
    key, fingerprint = make_key(deor_root, work)
    seed = work / "iris_logreg.seed.py"
    build_seed(deor_root, key, trained["model"], seed)
    return {
        "fingerprint": fingerprint,
        "inputs": (work / "train" / "holdout_inputs.json").read_text(),
        "key": key,
        "model": trained["model"],
        "seed": seed,
        "sklearn_predictions": trained["sklearn_predictions"],
        "summary": trained["summary"],
    }
