"""Read optional digitizer identity metadata stored beside or inside captures."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import yaml

log = logging.getLogger(__name__)


def capture_measurement(path: Path) -> Mapping[str, Any]:
    """Return saved per-channel metadata, without inferring identity from filenames."""
    measurement = _capture_configuration(path).get("measurement")
    return measurement if isinstance(measurement, Mapping) else {}


def capture_session_id(path: Path) -> str | None:
    session = capture_measurement(path).get("coincidence")
    value = session.get("session_id") if isinstance(session, Mapping) else None
    return value if isinstance(value, str) and value else None


def capture_connection(path: Path) -> Mapping[str, Any]:
    """Resolve the measured flat channel against the saved board topology."""
    configuration = _capture_configuration(Path(path))
    connection = configuration.get("connection")
    if not isinstance(connection, Mapping):
        return {}
    boards = connection.get("digitizers")
    if not isinstance(boards, list) or not boards:
        return connection
    measurement = configuration.get("measurement")
    topology = connection.get("channel_topology")
    if not isinstance(measurement, Mapping) or not isinstance(topology, Mapping):
        return connection if len(boards) == 1 else {}
    flat = measurement.get("channel")
    label = topology.get(str(flat), topology.get(flat))
    if not isinstance(label, str):
        return {}
    board_id, sep, channel = label.partition(":CH")
    if not sep or not channel.isdecimal():
        return {}
    matches = [b for b in boards if isinstance(b, Mapping) and b.get("id") == board_id]
    if len(matches) != 1 or not matches[0].get("ip"):
        return {}
    return {**connection, **matches[0], "local_channel": int(channel)}


def capture_digitizer_info(path: Path) -> dict[str, object]:
    """Return available connection metadata without guessing absent identity fields."""
    connection = capture_connection(path)
    result: dict[str, object] = {}
    host = connection.get("ip")
    port = connection.get("port")
    if host is not None:
        endpoint = str(host)
        if port is not None:
            endpoint = f"{endpoint}:{port}"
        result["device endpoint"] = endpoint
    else:
        result["device endpoint"] = "Not embedded in source file"
    if connection.get("backend") is not None:
        result["backend"] = connection["backend"]
    if connection.get("channels") is not None:
        result["configured channels"] = connection["channels"]
    return result


def _capture_configuration(path: Path) -> Mapping[str, Any]:
    if path.suffix.lower() in {".h5", ".hdf5"}:
        try:
            with h5py.File(path, "r", swmr=True) as file:
                if "configuration_yaml" in file:
                    value = file["configuration_yaml"][()]
                    text = value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    return _yaml_mapping(text, path)
        except (OSError, ValueError):
            log.warning("Could not read embedded capture metadata from %s", path, exc_info=True)
    elif path.suffix.lower() == ".root":
        try:
            import uproot

            with uproot.open(path) as file:
                if "configuration_yaml" in file:
                    return _yaml_mapping(str(file["configuration_yaml"]), path)
        except (OSError, ValueError):
            log.warning("Could not read embedded capture metadata from %s", path, exc_info=True)

    candidates = (path.with_suffix(".yaml"), path.parent / "configuration.yaml")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            return _yaml_mapping(candidate.read_text(encoding="utf-8"), candidate)
        except OSError:
            log.warning("Could not read capture metadata from %s", candidate, exc_info=True)
    return {}


def _yaml_mapping(text: str, source: Path) -> Mapping[str, Any]:
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        log.warning("Ignoring invalid capture metadata YAML from %s", source, exc_info=True)
        return {}
    return value if isinstance(value, Mapping) else {}
