"""Command line for registering channels, loading seeds, and running inputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from channel_models import __version__
from channel_models.deor_tool import check_fingerprint, resolve_deor_root
from channel_models.errors import ChannelError
from channel_models.http_api import serve
from channel_models.jsonio import dumps
from channel_models.service import load_seed, result_text, run_channel
from channel_models.store import (
    LOOPBACK_HOSTS,
    add_channel,
    list_channels,
    prepare_state,
    read_channel,
)


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except ChannelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


def _main(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(
        prog="channel-models",
        description=(
            "Verify a deor seed with python3 -m deor, unpack it into a channel, "
            "and run the ONNX model inside on real input."
        ),
    )
    parser.add_argument("--version", action="version", version=f"channel-models {__version__}")
    parser.add_argument(
        "--state",
        default=None,
        help="directory for channel state (default: ./.channel-models or $CHANNEL_MODELS_STATE)",
    )
    parser.add_argument(
        "--deor-root",
        default=None,
        help="checkout of fitzyracing1/deor (default: $DEOR_ROOT). "
        "Verification runs as python3 -m deor with PYTHONPATH=src.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    add = sub.add_parser("add", aliases=["register"], help="register a channel")
    add.add_argument("name")
    add.add_argument("--trust", action="append", required=True, metavar="FINGERPRINT")
    add.add_argument("--input", choices=("stdin", "file", "http"), required=True)
    add.add_argument("--input-path", help="file to read when --input file")
    add.add_argument("--output", choices=("stdout", "file"), required=True)
    add.add_argument("--output-path", help="file to write when --output file")
    add.add_argument("--host", default="127.0.0.1", help="HTTP listen host (default 127.0.0.1)")
    add.add_argument("--port", type=int, default=8765, help="HTTP listen port (default 8765)")
    add.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-loopback --host to be stored for serve",
    )

    listing = sub.add_parser("list", help="list channels")
    listing.add_argument("--json", action="store_true")

    sub.add_parser("show", help="print one channel record").add_argument("name")

    load = sub.add_parser("load", help="trusted-verify a seed and unpack it into a channel")
    load.add_argument("name")
    load.add_argument("seed")

    run = sub.add_parser("run", help="run one input through a loaded channel")
    run.add_argument("name")
    run.add_argument("--input", dest="input_path", help="JSON file, or - for stdin")
    run.add_argument("--output", dest="output_path", help="output file, or - for stdout")

    server = sub.add_parser("serve", help="accept JSON input on a local HTTP endpoint")
    server.add_argument("name")
    server.add_argument("--host", default=None)
    server.add_argument("--port", type=int, default=None)
    server.add_argument("--allow-remote", action="store_true")

    args = parser.parse_args(argv)
    state = prepare_state(_state_path(args.state))
    deor_root = resolve_deor_root(args.deor_root if args.deor_root is not None else _env("DEOR_ROOT"))

    if args.cmd in {"add", "register"}:
        trust = _trust_list(args.trust)
        _add(state, args, trust)
        print(f"registered {args.name}")
        return 0
    if args.cmd == "list":
        records = list_channels(state)
        if args.json:
            sys.stdout.write(dumps(records))
        else:
            _print_list(records)
        return 0
    if args.cmd == "show":
        sys.stdout.write(dumps(read_channel(state, args.name)))
        return 0
    if args.cmd == "load":
        loaded = load_seed(state, args.name, Path(args.seed), deor_root)
        sys.stdout.write(_format_load(args.name, loaded))
        return 0
    if args.cmd == "run":
        record = read_channel(state, args.name)
        raw = _read_input(record, args.input_path)
        document = run_channel(state, args.name, raw, deor_root)
        _write_output(record, args.output_path, result_text(document))
        if not document["ran"]:
            print(document["message"], file=sys.stderr)
            return 2
        return 0
    if args.cmd == "serve":
        record = read_channel(state, args.name)
        host = args.host or record["http"]["host"]
        port = record["http"]["port"] if args.port is None else args.port
        serve(state, args.name, host, port, deor_root, allow_remote=args.allow_remote)
        return 0
    raise ChannelError(f"unknown command {args.cmd}")


def _add(state: Path, args: argparse.Namespace, trust: list[str]) -> None:
    if args.input == "file" and not args.input_path:
        raise ChannelError("--input file requires --input-path")
    if args.output == "file" and not args.output_path:
        raise ChannelError("--output file requires --output-path")
    if args.port < 0 or args.port > 65535:
        raise ChannelError("--port must be between 0 and 65535")
    if args.host not in LOOPBACK_HOSTS and not args.allow_remote:
        raise ChannelError(
            f"refusing to store non-loopback host {args.host}; pass --allow-remote to allow it"
        )
    add_channel(
        state,
        args.name,
        trust=trust,
        input_spec={"kind": args.input, "path": args.input_path},
        output_spec={"kind": args.output, "path": args.output_path},
        http_spec={"host": args.host, "port": args.port},
    )


def _trust_list(values: list[str]) -> list[str]:
    seen: list[str] = []
    for value in values:
        fingerprint = check_fingerprint(value)
        if fingerprint not in seen:
            seen.append(fingerprint)
    return seen


def _read_input(record: dict, override: str | None) -> bytes:
    if override == "-":
        return sys.stdin.buffer.read()
    if override:
        return _read_file(override)
    kind = record["input"]["kind"]
    if kind == "stdin":
        return sys.stdin.buffer.read()
    if kind == "file":
        return _read_file(record["input"]["path"])
    raise ChannelError("channel input is http; use serve, or pass --input")


def _read_file(path: str) -> bytes:
    file_path = Path(path)
    if not file_path.is_file():
        raise ChannelError(f"input file not found: {file_path}")
    return file_path.read_bytes()


def _write_output(record: dict, override: str | None, text: str) -> None:
    if override == "-":
        sys.stdout.write(text)
        return
    if override:
        _write_file(override, text)
        return
    if record["output"]["kind"] == "stdout":
        sys.stdout.write(text)
        return
    _write_file(record["output"]["path"], text)


def _write_file(path: str, text: str) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    print(f"wrote {dest}", file=sys.stderr)


def _format_load(name: str, loaded: dict) -> str:
    lines = [
        f"channel {name}",
        f"signer {loaded['signer_fingerprint']}",
        f"verifier {loaded['verifier']}",
        f"seed_sha256 {loaded['seed_sha256']}",
        f"payload {loaded['payload_name']}",
        f"payload_sha256 {loaded['payload_sha256']}",
    ]
    if loaded["runnable"]:
        lines.append(f"model onnx sha256 {loaded['model_sha256']}")
        lines.append(f"features {loaded['model_features']}")
    else:
        lines.append(loaded["message"])
    return "\n".join(lines) + "\n"


def _print_list(records: list[dict]) -> None:
    if not records:
        print("no channels")
        return
    rows = [("NAME", "TRUST", "INPUT", "OUTPUT", "STATUS")]
    for record in records:
        loaded = record.get("loaded")
        if not isinstance(loaded, dict):
            status = "no seed"
        elif loaded.get("runnable"):
            status = f"onnx {loaded.get('payload_name')}"
        else:
            status = f"not a model ({loaded.get('payload_name')})"
        rows.append(
            (
                record["name"],
                ",".join(record["trust"]),
                record["input"]["kind"],
                record["output"]["kind"],
                status,
            )
        )
    widths = [max(len(row[index]) for row in rows) for index in range(5)]
    for row in rows:
        print("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)))


def _state_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    env = _env("CHANNEL_MODELS_STATE")
    if env:
        return Path(env)
    return Path(".channel-models")


def _env(name: str) -> str | None:
    import os

    value = os.environ.get(name)
    return value if value else None
