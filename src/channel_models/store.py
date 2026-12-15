"""On-disk channel registry. Keys are never stored here."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from channel_models.errors import ChannelError, NotLoadedError

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def check_name(name: str) -> str:
    if not _NAME_RE.fullmatch(name):
        raise ChannelError(
            "channel name must be 1-64 characters of letters, digits, '_' or '-', starting with a letter or digit"
        )
    return name


def prepare_state(path: Path) -> Path:
    state = path.expanduser().resolve()
    channels = state / "channels"
    channels.mkdir(parents=True, exist_ok=True)
    os.chmod(state, 0o700)
    os.chmod(channels, 0o700)
    return state


def channel_dir(state: Path, name: str) -> Path:
    return state / "channels" / check_name(name)


def channel_file(state: Path, name: str) -> Path:
    return channel_dir(state, name) / "channel.json"


def add_channel(
    state: Path,
    name: str,
    *,
    trust: list[str],
    input_spec: dict,
    output_spec: dict,
    http_spec: dict,
) -> dict:
    check_name(name)
    if not trust:
        raise ChannelError("a channel needs at least one --trust ed25519:<fingerprint>")
    directory = channel_dir(state, name)
    if directory.exists():
        raise ChannelError(f"channel {name} already exists")
    record = {
        "v": 1,
        "name": name,
        "trust": trust,
        "input": input_spec,
        "output": output_spec,
        "http": http_spec,
        "loaded": None,
    }
    directory.mkdir(mode=0o700)
    os.chmod(directory, 0o700)
    _write_json(directory / "channel.json", record)
    return record


def read_channel(state: Path, name: str) -> dict:
    path = channel_file(state, name)
    if not path.is_file():
        raise ChannelError(f"no channel named {name}")
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ChannelError(f"channel {name} has unreadable channel.json") from exc
    if not isinstance(record, dict) or record.get("name") != name:
        raise ChannelError(f"channel {name} record is corrupt")
    return record


def write_channel(state: Path, record: dict) -> None:
    path = channel_file(state, record["name"])
    _write_json(path, record)


def list_channels(state: Path) -> list[dict]:
    root = state / "channels"
    if not root.is_dir():
        return []
    records = []
    for child in sorted(root.iterdir()):
        if (child / "channel.json").is_file():
            records.append(read_channel(state, child.name))
    return records


def require_loaded(record: dict) -> dict:
    loaded = record.get("loaded")
    if not isinstance(loaded, dict):
        raise NotLoadedError(f"channel {record['name']} has no seed loaded")
    return loaded


def _write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)
    os.chmod(path, 0o600)
