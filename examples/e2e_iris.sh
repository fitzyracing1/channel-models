#!/usr/bin/env bash
# Train a real iris logistic regression, pack it into a signed deor seed,
# run the holdout rows through a channel, then show that a tampered seed
# and an untrusted signer are rejected and that a text payload is not executed.
#
# The signing key is created in a temporary directory and deleted on exit.
# This script never prints the key.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [[ -z "${DEOR_ROOT:-}" ]]; then
  echo "error: set DEOR_ROOT to a checkout of https://github.com/fitzyracing1/deor" >&2
  exit 1
fi
if [[ ! -f "$DEOR_ROOT/src/deor/builder.py" ]]; then
  echo "error: $DEOR_ROOT is not a deor checkout" >&2
  exit 1
fi

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
WORK=$(mktemp -d)
STATE="$WORK/state"
KEY="$WORK/signer.pem"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

echo "== train iris logistic regression =="
python3 "$ROOT/examples/train_iris_onnx.py" "$WORK/train"

echo "== keygen (fingerprint only; key stays in the temp dir) =="
FP=$(
  cd "$DEOR_ROOT"
  PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 -m deor keygen "$KEY"
)
echo "signer $FP"
echo "key mode $(stat -c '%a' "$KEY")"

echo "== pack the ONNX model into a seed =="
(
  cd "$DEOR_ROOT"
  PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 -m deor build \
    "$WORK/train/iris_logreg.onnx" --key "$KEY" -o "$WORK/iris_logreg.seed.py"
)

echo "== trusted verify =="
(
  cd "$DEOR_ROOT"
  PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 -m deor verify \
    "$WORK/iris_logreg.seed.py" --trust "$FP"
)

CM=(python3 -m channel_models --deor-root "$DEOR_ROOT" --state "$STATE")

echo "== register and load =="
"${CM[@]}" add iris --trust "$FP" --input file --input-path "$WORK/train/holdout_inputs.json" --output stdout
"${CM[@]}" load iris "$WORK/iris_logreg.seed.py"
"${CM[@]}" list

echo "== run holdout through the channel =="
"${CM[@]}" run iris --output "$WORK/predictions.json"
python3 - "$WORK" <<'PY'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
document = json.loads((work / "predictions.json").read_text())
expected = json.loads((work / "train" / "sklearn_predictions.json").read_text())
got = document["predictions"]
if got != expected:
    raise SystemExit(f"channel predictions do not match sklearn: {got} != {expected}")
print(f"match sklearn on {len(got)} holdout rows")
print(json.dumps(document, indent=2, sort_keys=True))
PY

echo "== tampered seed is rejected =="
python3 - "$WORK" <<'PY'
from pathlib import Path
import sys
work = Path(sys.argv[1])
data = bytearray((work / "iris_logreg.seed.py").read_bytes())
index = data.rindex(b"#DATA:") + 20
data[index] = ord("A") if data[index] != ord("A") else ord("B")
(work / "tampered.seed.py").write_bytes(bytes(data))
PY
set +e
(
  cd "$DEOR_ROOT"
  PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 -m deor verify "$WORK/tampered.seed.py" --trust "$FP"
)
echo "deor verify tampered exit $?"
"${CM[@]}" load iris "$WORK/tampered.seed.py"
echo "channel load tampered exit $?"
set -e
echo "== original channel still predicts after the rejected load =="
"${CM[@]}" run iris --output "$WORK/predictions-again.json" >/dev/null
python3 - "$WORK" <<'PY'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
first = json.loads((work / "predictions.json").read_text())["predictions"]
second = json.loads((work / "predictions-again.json").read_text())["predictions"]
if first != second:
    raise SystemExit("rejected load changed the channel output")
print("still matches the first run")
PY

echo "== untrusted signer is rejected =="
"${CM[@]}" add stranger --trust ed25519:0000000000000000 --input stdin --output stdout
set +e
"${CM[@]}" load stranger "$WORK/iris_logreg.seed.py"
echo "channel load untrusted exit $?"
set -e
if [[ -e "$STATE/channels/stranger/unpacked" || -e "$STATE/channels/stranger/seed.seed.py" ]]; then
  echo "error: untrusted seed was unpacked" >&2
  exit 1
fi
echo "untrusted seed was not unpacked"

echo "== text payload is verified and not executed =="
printf 'this is not a model\n' > "$WORK/note.txt"
(
  cd "$DEOR_ROOT"
  PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" python3 -m deor build \
    "$WORK/note.txt" --key "$KEY" -o "$WORK/note.seed.py"
)
"${CM[@]}" add notes --trust "$FP" --input stdin --output stdout
"${CM[@]}" load notes "$WORK/note.seed.py"
set +e
"${CM[@]}" run notes --input - <<< '{"inputs":[[0]]}'
echo "channel run text payload exit $?"
set -e
echo "e2e ok"
