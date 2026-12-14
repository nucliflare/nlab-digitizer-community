"""Select direct IIO devices by the board-local identity exposed by the driver."""

from __future__ import annotations

import iio


def _device_number(device: iio.Device) -> int:
    """Return the numeric part of an ``iio:deviceN`` identifier.

    This matches the PetaLinux reference client and makes index-based selection
    deterministic. It does *not* turn probe order into physical
    channel identity: user-api.md explicitly says that A/B pairing requires
    platform-device links and the ewt,pulse-processor phandle, neither of
    which is exposed by the tested remote IIO context.
    """
    try:
        return int(device.id.rsplit("device", 1)[1])
    except (AttributeError, IndexError, ValueError):
        return 1 << 30


def _devices_named(context: iio.Context, name: str) -> list[iio.Device]:
    return sorted(
        (device for device in context.devices if device.name == name),
        key=_device_number,
    )


def _device_for_channel(
    context: iio.Context,
    name: str,
    channel: int,
) -> iio.Device | None:
    """Return the same-name device whose ``channel_index`` equals *channel*.

    All four per-channel cores (``vdpp_scope``, ``vdpp_input_filter``,
    ``vdpp_pulse_processor``, ``vdpp_lm_frame``) report the read-only DT
    identity ``channel_index`` (0 = input A, 1 = input B) over iiod; scope and
    input filter gained it in PetaLinux 03f312d. user-api.md asks clients to
    reject missing, duplicate or invalid identities rather than pair devices
    by probe-derived ``iio:deviceN`` IDs. Only when no instance of *name*
    reports it (an older image) is the deterministic sorted-device order kept;
    that order does not prove physical channel identity.
    """
    devices = _devices_named(context, name)
    indexed = [device for device in devices if "channel_index" in device.attrs]
    if not indexed:
        return devices[channel] if channel < len(devices) else None
    if len(indexed) != len(devices):
        raise RuntimeError(
            f"'{name}' exposes channel_index on only {len(indexed)} of "
            f"{len(devices)} devices; refusing ambiguous channel pairing"
        )
    by_index: dict[int, list[iio.Device]] = {}
    for device in devices:
        raw = str(device.attrs["channel_index"].value).strip()
        if not raw.isdigit():
            raise RuntimeError(
                f"'{name}' {getattr(device, 'id', '?')} reports invalid "
                f"channel_index {raw!r}; refusing ambiguous channel pairing"
            )
        by_index.setdefault(int(raw), []).append(device)
    duplicated = sorted(index for index, found in by_index.items() if len(found) > 1)
    if duplicated:
        raise RuntimeError(
            f"'{name}' reports duplicate channel_index {duplicated}; "
            "refusing ambiguous channel pairing"
        )
    if channel not in by_index:
        raise RuntimeError(
            f"no '{name}' device with channel_index={channel}; "
            f"found {sorted(by_index)}"
        )
    return by_index[channel][0]
