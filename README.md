# channel-models

A channel is a named route that takes one [deor](https://github.com/fitzyracing1/deor) seed, checks its signature with deor's trusted verifier, unpacks the payload into that channel's directory, and — when the payload is an ONNX model — runs it on real input.

The first supported model is a multinomial logistic regression trained on the iris dataset and exported as ONNX. Inference is [ONNX Runtime](https://onnxruntime.ai/) on CPU. Predictions below are that runtime's output, compared with scikit-learn's `predict` on the same fitted coefficients.

## What is real

Verification does not use the seed's decoder. Every accept/reject decision calls:

```bash
cd "$DEOR_ROOT" && PYTHONPATH=src python3 -m deor verify SEED --trust ed25519:FINGERPRINT
```

`DEOR_ROOT` is a checkout of [fitzyracing1/deor](https://github.com/fitzyracing1/deor). This repo was tested against commit `107481e957a917c948c6a43cc1fed8ff81296b05`. deor's `--trust` flag takes one fingerprint, so a channel with several trusted signers runs that command once per fingerprint and stops at the first success. If every pin fails, one unpinned `python3 -m deor verify` distinguishes a bad signature from a valid signature by someone who is not on the list. An empty allowlist rejects every seed.

deor documents that a rewritten decoder can print `OK` about itself. `tests/test_reject.py` builds that case: the seed's own `verify` exits 0, `python3 -m deor verify` does not, and the channel does not unpack it.

After the trusted check succeeds, the channel reads the signed `#META` line (name, size, sha256), runs the seed's `info`, and unpacks with the seed's `unpack`. Unpack is refused if `info` disagrees with `#META` or if the unpacked bytes' sha256 or size disagree with the signed metadata. A failed load deletes its scratch directory and leaves a previously loaded seed in place.

`run` and `serve` call `python3 -m deor verify` again. They also require the stored seed bytes and the unpacked file to still match the load record and the signed hash. Replacing either file on disk fails closed until `load`.

The ONNX graph is `MatMul`, `Add`, and `ArgMax` over the fitted coefficient matrix and intercept, stored as float64 initializers. That is scikit-learn's decision function `X @ coef_.T + intercept_`, then the class index. It is not a table of labels. The runtime asks ONNX Runtime for `CPUExecutionProvider` and does not set a custom-op library path or an optimized-model output file.

Training uses `sklearn.datasets.load_iris` (Fisher's iris measurements as shipped with scikit-learn: sepal length, sepal width, petal length, petal width, in centimeters) and `LogisticRegression(solver="lbfgs")`. The split is stratified, `test_size=0.25`, `random_state=0`: 112 rows to fit, 38 held out. On this machine the holdout accuracy was 38/38. Iris is linearly easy; that score is what `classifier.score` returned, and the channel's label vector matched `classifier.predict` on those 38 rows. The integers are class indices, not names: 0 setosa, 1 versicolor, 2 virginica. The channel does not rename them.

Every run emits provenance: seed sha256, signer fingerprint, model sha256, payload name, payload sha256, input sha256, and the verifier command. When the payload is not an ONNX model, `model_sha256` and `model_format` are null and the process exits 2. There is no prediction field.

## What is not supported

- Models that are not a single-input ONNX file. Joblib, pickle, PyTorch, TensorFlow, text, JSON, and zip payloads are not executed. After a valid signature they are unpacked and described (`text`, `binary`, `zip`, or an ONNX file this channel will not run, such as one with several inputs).
- GPU inference.
- A deor payload that is more than one file. deor packs one file; the payload name in `#META` has to be a single path component.
- Using the seed's `verify` command as the trust decision.
- A sandbox against an allowlisted signer. The signer allowlist is the trust boundary. ONNX Runtime executes the graph. This does not claim to contain a hostile model from a signer you pinned.
- Binding an address other than loopback (`127.0.0.1`, `localhost`, `::1`) unless you pass `--allow-remote`.
- Encrypted private keys, key arguments, or storing a key in the channel directory. This program never opens a private key. Signing is deor's job.

## Channel layout

State defaults to `./.channel-models` (or `$CHANNEL_MODELS_STATE`, or `--state`). The directory is mode `0700`.

```
.channel-models/channels/<name>/
  channel.json      trust list, input, output, HTTP bind, load record
  seed.seed.py      the seed that passed verification
  unpacked/<file>   the payload, only after the signed hash matches
```

`channel.json` holds fingerprints and paths. It does not hold key material.

Input is `stdin`, `file` (`--input-path`, read from the current working directory when the path is relative), or `http`. Output is `stdout` or `file`. `run` can override both with `--input` and `--output` (`-` is stdin or stdout). A channel whose input is `http` has nothing to read until `serve`, unless you pass `--input`.

`serve` listens, prints `listening http://HOST:PORT` on stdout, and accepts:

- `GET /health` — whether a seed is loaded and whether it is a runnable ONNX model. No key material.
- `POST /run` and `POST /predict` — JSON body, response is the same document as `run`.

HTTP statuses: 200 predictions, 422 payload is not a model, 403 verification failed, 400 bad input, 409 no seed loaded, 404 unknown path. Request logs are the request line only. Bodies are not logged.

Input JSON is `{"inputs": [[...], ...]}` or a list of rows. A single row (a flat list of numbers) is one sample. Values must be finite. The row width must match the model's feature count.

Exit codes: `0` the model ran, `2` the payload is not a runnable ONNX model (JSON on the output sink, one sentence on stderr), `1` refused or invalid input.

## Keys

Create and use a key only through deor, by path or stdin:

```bash
cd "$DEOR_ROOT" && PYTHONPATH=src python3 -m deor keygen /path/to/signer.pem
cd "$DEOR_ROOT" && PYTHONPATH=src python3 -m deor build model.onnx --key /path/to/signer.pem -o model.seed.py
# or: --key -   and a PEM on stdin
```

`keygen` prints the fingerprint and writes the PEM at mode `0600`. It refuses to overwrite. The private key is not embedded in the seed and is not passed as a value argument. `*.pem` is gitignored. The end-to-end script keeps the key in a temporary directory and deletes that directory on exit. The fingerprint in the transcript below is public; the key from that run is gone, and the next run generates a different one. Training is deterministic (`random_state=0`), so the prediction vector stays the same.

## Install and test

Python 3.10 or newer.

```bash
python3 -m pip install -e ".[dev]"
git clone https://github.com/fitzyracing1/deor.git
git -C deor checkout 107481e957a917c948c6a43cc1fed8ff81296b05
export DEOR_ROOT="$PWD/deor"
python3 -m pytest -q
```

The dev extra installs `cryptography` (deor needs it to build and to verify), `scikit-learn`, `onnx`, and `pytest`. Running a channel that is already loaded needs `numpy` and `onnxruntime` only. Training the example also needs `scikit-learn` and `onnx` (`pip install -e ".[train]"`).

`.github/workflows/test.yml` clones that deor commit and runs `python3 -m pytest -q`. Locally, that command reported `12 passed`.

CLI, with the same `--deor-root` / `DEOR_ROOT` and `--state` / `CHANNEL_MODELS_STATE` on every command:

```bash
channel-models add NAME \
  --trust ed25519:FINGERPRINT \
  --input stdin|file|http --input-path PATH \
  --output stdout|file --output-path PATH
channel-models load NAME SEED.seed.py
channel-models run NAME --input rows.json
channel-models list
channel-models serve NAME --host 127.0.0.1 --port 8765
```

`register` is an alias of `add`.

## End-to-end run

From this repo, with deor checked out and the dependencies above installed:

```bash
DEOR_ROOT=/path/to/deor examples/e2e_iris.sh
```

The script trains the model, runs `deor keygen` and `deor build`, verifies with `python3 -m deor verify --trust`, loads the seed into a channel, runs the 38 holdout rows, checks those labels against scikit-learn, then shows a tampered seed, an untrusted signer, and a signed text file. This is the output of that command with `DEOR_ROOT=/agent/repos/deor` (the temporary directory name is chosen by `mktemp`):

```
== train iris logistic regression ==
{
  "dataset": "sklearn.datasets.load_iris",
  "estimator": "sklearn.linear_model.LogisticRegression",
  "solver": "lbfgs",
  "n_train": 112,
  "n_holdout": 38,
  "n_features": 4,
  "holdout_accuracy": 1.0,
  "classes": [
    "setosa",
    "versicolor",
    "virginica"
  ],
  "random_state": 0,
  "test_size": 0.25,
  "stratify": true,
  "model": "iris_logreg.onnx"
}
wrote /tmp/tmp.qbsntezqD6/train/iris_logreg.onnx
== keygen (fingerprint only; key stays in the temp dir) ==
signer ed25519:9e876541873c97b7
key mode 600
== pack the ONNX model into a seed ==
wrote /tmp/tmp.qbsntezqD6/iris_logreg.seed.py: 6601 bytes, signer ed25519:9e876541873c97b7
== trusted verify ==
OK signature valid, signer ed25519:9e876541873c97b7
== register and load ==
registered iris
channel iris
signer ed25519:9e876541873c97b7
verifier python3 -m deor verify --trust ed25519:9e876541873c97b7
seed_sha256 fb74757f11ff6755dcb88c3fa0a0603bbc45a32450615cf676eb539737df7735
payload iris_logreg.onnx
payload_sha256 0374687729d3bb14dc88408967a933f9ba5271a2a32a55f25cb7c9faef9b1c32
model onnx sha256 0374687729d3bb14dc88408967a933f9ba5271a2a32a55f25cb7c9faef9b1c32
features 4
NAME  TRUST                     INPUT  OUTPUT  STATUS               
iris  ed25519:9e876541873c97b7  file   stdout  onnx iris_logreg.onnx
== run holdout through the channel ==
wrote /tmp/tmp.qbsntezqD6/predictions.json
match sklearn on 38 holdout rows
{
  "channel": "iris",
  "predictions": [
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    0,
    1,
    2,
    2,
    2,
    1,
    2,
    1,
    0,
    0,
    2,
    0,
    1,
    2,
    1,
    1,
    0,
    2,
    0,
    0,
    1,
    2,
    1,
    0,
    1,
    2,
    2,
    0,
    1,
    2,
    2
  ],
  "provenance": {
    "input_sha256": "4da68c1f315d481b37e26764c0b27869f6ed9c8d89db13ce0db2514da3633dcc",
    "model_format": "onnx",
    "model_sha256": "0374687729d3bb14dc88408967a933f9ba5271a2a32a55f25cb7c9faef9b1c32",
    "payload_name": "iris_logreg.onnx",
    "payload_sha256": "0374687729d3bb14dc88408967a933f9ba5271a2a32a55f25cb7c9faef9b1c32",
    "seed_sha256": "fb74757f11ff6755dcb88c3fa0a0603bbc45a32450615cf676eb539737df7735",
    "signer_fingerprint": "ed25519:9e876541873c97b7",
    "verifier": "python3 -m deor verify --trust ed25519:9e876541873c97b7"
  },
  "ran": true
}
== tampered seed is rejected ==
error: SIGNATURE INVALID
deor verify tampered exit 1
error: trusted verifier rejected the seed: SIGNATURE INVALID
channel load tampered exit 1
== original channel still predicts after the rejected load ==
wrote /tmp/tmp.qbsntezqD6/predictions-again.json
still matches the first run
== untrusted signer is rejected ==
registered stranger
error: signer ed25519:9e876541873c97b7 is not in this channel's allowlist
channel load untrusted exit 1
untrusted seed was not unpacked
== text payload is verified and not executed ==
wrote /tmp/tmp.qbsntezqD6/note.seed.py: 5916 bytes, signer ed25519:9e876541873c97b7
registered notes
channel notes
signer ed25519:9e876541873c97b7
verifier python3 -m deor verify --trust ed25519:9e876541873c97b7
seed_sha256 50873b393eb585e1d7676e91b9a2d273864a656d359eff7b18782d263fa5f243
payload note.txt
payload_sha256 78673a5333cc824478787d9d48346b6a7b546022d8d60feaa4923a18ab0c3ab3
Payload 'note.txt' is not a runnable ONNX model (text, 20 bytes). This channel did not execute it.
Payload 'note.txt' is not a runnable ONNX model (text, 20 bytes). This channel did not execute it.
{
  "channel": "notes",
  "message": "Payload 'note.txt' is not a runnable ONNX model (text, 20 bytes). This channel did not execute it.",
  "provenance": {
    "input_sha256": "c2e08548bc92dae65432904010ea7fe16eaf83df433513980912f0e8b5abffa7",
    "model_format": null,
    "model_sha256": null,
    "payload_name": "note.txt",
    "payload_sha256": "78673a5333cc824478787d9d48346b6a7b546022d8d60feaa4923a18ab0c3ab3",
    "seed_sha256": "50873b393eb585e1d7676e91b9a2d273864a656d359eff7b18782d263fa5f243",
    "signer_fingerprint": "ed25519:9e876541873c97b7",
    "verifier": "python3 -m deor verify --trust ed25519:9e876541873c97b7"
  },
  "ran": false
}
channel run text payload exit 2
e2e ok
```

The text-payload sentence appears twice because `load` prints it and `run` prints it again on stderr before the JSON. The JSON has `"ran": false` and no `predictions` field. The tampered-seed line `error: SIGNATURE INVALID` is deor's verifier; the following line is the channel refusing `load`. The original channel's holdout labels did not change.

## Public seeds that already existed

No `*.seed.py` file was found, so there was no existing seed to verify, unpack, or run. The iris seed and the text seed in the transcript were created for this proof.

Search, on 15 December 2026:

- `fitzyracing1/deor` at `107481e` (`main`) and the only older commit `9cc2d6a` (when the package was still named `self_seed`). No `*.seed.py` in either tree. No `examples/` directory. Tests generate seeds in a temporary directory and do not keep them. No GitHub releases.
- `deor` branch `hardening` (`ee8dfce`). Its `tests/fixtures/stub_v1_r1.py` is the v1 decoder stub (same blob as `src/deor/stub.py` on main), not a packed seed. No `*.seed.py`.
- `fitzyracing1/deor-seed-template` on `main` and `template-setup`. The tree has `payload/hello.txt` ("Hello from the deor seed template.") and a workflow that would upload `dist/*.seed.py`. It does not commit a seed. Both Actions runs (`48228204267`, `48228481727`) failed on the step "Check signing secret is configured" and skipped the build and upload steps. No releases and no artifacts.
- All 350 public repositories under `fitzyracing1`, default branch, blobless clone, `git ls-tree` for names ending in `.seed.py`: none. `git grep` for `# deor v1` and `#SIG:`: only `deor`'s `README.md`, `src/deor/builder.py`, `src/deor/stub.py`, and `tests/test_self_seed.py`. `python3 -m deor verify` on each of those four files exits 1 with `missing signature line`.
- Two public repositories had no commits (`mini-redis-python`, `mars-suit-communication-ai-cpu-`), so they had no tree to search.
- Nearby names that are not deor seeds: `uasp-seeds` (`*.seed.json` task prompts), `seed-library` and `subbit-seeds` (sub-bit weight coding), `secure-agent-seeds` (a disclosure, no seed file), `lost-code-bot/findings/seed.py` (a script that fills a findings queue). None of these are `*.seed.py` deor seeds.
- `/cursor/stores/bot` was mounted and empty. No `*.seed.py` anywhere under `/cursor/stores`.
- GitHub code search returned no matches, including for deor's own source, so it was not treated as evidence. The clone, `git ls-tree`, and `git grep` results above are.
- 511 private repositories were outside this search. The request was for public repositories.
- Non-default branches: 188 of those public repositories had 469 other branch tips. Each tip was fetched at depth 1 and listed with `git ls-tree`. None contained a `*.seed.py` file, and none of those fetches failed. `deor` (`main`, `hardening`) and `deor-seed-template` (`main`, `template-setup`) are included in that set and were also inspected by hand above.
