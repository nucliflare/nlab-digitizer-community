"""Convert raw DMA binary files to HDF5 for scientific analysis."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO, TypedDict

import h5py
import numpy as np

from nlab.hardware.digitizer.dma import (
    _EVENT_DTYPE,
    _LM_EVENT_DTYPE,
    FILE_HEADER_STRUCT,
    FILE_MAGIC,
    FILE_VERSION,
    IIO_LM_FILE_VERSION,
    IIO_LM_FRAME_BYTES,
    IIO_LM_FRAME_RECORDS,
    IIO_LM_UNQUALIFIED_SCHEMA,
    SCOPE_ADC_SAMPLE_PERIOD_NS,
    SCOPE_TIMESTAMP_WORDS,
)
from nlab.hardware.digitizer.iio_listmode import (
    VDPP_ZC_CALC_SCHEMA,
    cfd_interpolation_samples,
    cfd_valid,
)
from nlab.hardware.digitizer.mca_capture import zc_timing_units

log = logging.getLogger(__name__)


class FileHeader(TypedDict):
    version: int
    channel: int
    timestamp: float
    frame_samples: int


class ConversionCancelledError(Exception):
    """The user cancelled an offline conversion."""


def require_decodable_schema(metadata: Mapping[str, Any]) -> None:
    """An explicit unsupported producer can only be kept as an opaque capture."""
    producer = metadata.get("producer_identity", {})
    if not isinstance(producer, Mapping):
        raise ValueError("Invalid producer identity")
    declared = producer.get("record_schema", "unknown")
    if declared not in ("unknown", VDPP_ZC_CALC_SCHEMA):
        raise ValueError(f"Unsupported record schema {declared!r}. Keep the raw capture.")
    client = metadata.get("client_record_schema")
    if client not in (None, "unknown", IIO_LM_UNQUALIFIED_SCHEMA, VDPP_ZC_CALC_SCHEMA):
        raise ValueError(f"Unsupported client record schema {client!r}")
    if declared == VDPP_ZC_CALC_SCHEMA and client not in (None, declared):
        raise ValueError("Producer and client record schemas disagree")


def read_capture_sidecar(src: Path) -> dict[str, Any] | None:
    """Inspect producer declarations without a second full-file read."""
    path = src.with_suffix(".json")
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"Capture metadata is not a JSON object: {path}")
    if metadata.get("format") != "nlab-iio-mca-ndma-v2":
        log.warning("Ignoring unrelated capture metadata sidecar: %s", path)
        return None
    require_decodable_schema(metadata)
    return metadata


def read_file_header(f: BinaryIO) -> FileHeader:
    raw = f.read(FILE_HEADER_STRUCT.size)
    if len(raw) < FILE_HEADER_STRUCT.size:
        raise ValueError("File too short for header")
    magic, version, channel, _, timestamp, frame_samples = FILE_HEADER_STRUCT.unpack(raw)
    if magic != FILE_MAGIC:
        raise ValueError(f"Invalid magic: {magic!r}, expected {FILE_MAGIC!r}")
    return {
        "version": int(version),
        "channel": int(channel),
        "timestamp": float(timestamp),
        "frame_samples": int(frame_samples),
    }


def ndma_layout(header: FileHeader, payload_bytes: int) -> tuple[np.dtype[Any], int]:
    """The alignment unit is a complete waveform or list-mode transport frame."""
    version, samples = header["version"], header["frame_samples"]
    if samples:
        if version != FILE_VERSION:
            raise ValueError(f"Unsupported Scope format version: {version}")
        samples -= SCOPE_TIMESTAMP_WORDS
        if samples <= 0:
            raise ValueError("Scope frame is too short for timestamp and waveform")
        dtype = np.dtype([("timestamp", "<u8"), ("samples", "<i2", (samples,))])
        alignment = dtype.itemsize
    elif version in (FILE_VERSION, IIO_LM_FILE_VERSION):
        dtype = _EVENT_DTYPE if version == FILE_VERSION else _LM_EVENT_DTYPE
        alignment = IIO_LM_FRAME_BYTES if version == IIO_LM_FILE_VERSION else dtype.itemsize
    else:
        raise ValueError(f"Unsupported MCA list-mode format version: {version}")
    if payload_bytes < 0 or payload_bytes % alignment:
        raise ValueError("Payload is not aligned to complete DMA frames / records")
    return dtype, alignment


def validate_capture_geometry(
    metadata: dict[str, Any], channel: int, count: int,
) -> None:
    expected = {
        "channel_index": channel, "record_bytes": _LM_EVENT_DTYPE.itemsize,
        "frame_records": IIO_LM_FRAME_RECORDS, "frame_bytes": IIO_LM_FRAME_BYTES,
        "frames": count // IIO_LM_FRAME_RECORDS, "records": count,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Capture metadata does not match the NDMA payload")


def _prepare_output(
    h5: h5py.File, header: FileHeader, dtype: np.dtype[Any], count: int,
    metadata: dict[str, Any] | None,
) -> None:
    def dataset(name: str, kind: Any, *width: int) -> h5py.Dataset:
        return h5.create_dataset(name, shape=(count, *width), dtype=kind,
                                 compression="gzip", compression_opts=4)

    h5.attrs["format_version"] = header["version"]
    h5.attrs["channel"] = header["channel"]
    h5.attrs["recording_timestamp"] = header["timestamp"]
    if header["frame_samples"]:
        samples = header["frame_samples"] - SCOPE_TIMESTAMP_WORDS
        h5.attrs["frame_samples"] = header["frame_samples"]
        h5.attrs["total_frames"] = count
        h5.attrs["samples_per_frame"] = samples
        dataset("waveforms", "<i2", samples).attrs["unit"] = "ADC counts (int16)"
        dataset("timestamps", "<u8").attrs["unit"] = "8 ns ticks"
        axis = np.arange(samples, dtype=np.int64) * SCOPE_ADC_SAMPLE_PERIOD_NS
        h5.create_dataset("time_ns", data=axis).attrs["unit"] = "nanoseconds"
        return
    h5.attrs["total_events"] = count
    events = dataset("events", dtype)
    events.attrs["fields"] = ", ".join(dtype.names or ())
    events.attrs["timestamp_unit"] = "8 ns ticks"
    dataset("timestamp", "<u8")
    if header["version"] == FILE_VERSION:
        dataset("energy", dtype["energy"])
        dataset("psd_zc", "<f8")
        return
    schema = (metadata or {}).get("client_record_schema") or IIO_LM_UNQUALIFIED_SCHEMA
    h5.attrs["client_record_schema"] = schema
    h5.attrs["transport_schema"] = "opaque[16]"
    h5.attrs["record_bytes"] = dtype.itemsize
    h5.attrs["frame_records"] = IIO_LM_FRAME_RECORDS
    h5.attrs["frame_bytes"] = IIO_LM_FRAME_BYTES
    h5.attrs["total_frames"] = count // IIO_LM_FRAME_RECORDS
    if metadata is not None:
        h5.attrs["capture_metadata_json"] = json.dumps(metadata, sort_keys=True)
        for key in ("driver_completed_frames", "driver_dma_fault", "driver_dma_error_count",
                    "list_deadtime_raw", "continuity_valid"):
            if key in metadata:
                h5.attrs[key] = metadata[key]
    events.attrs["zc_offset_format"] = "unsigned uint8; marker-selected units"
    events.attrs["zc_estimation_format"] = "signed Q2.14; marker-selected units"
    events.attrs["zc_timing_units"] = json.dumps(zc_timing_units(schema))
    for name in ("charge_energy", "trapezoid_energy"):
        dataset(name, dtype[name])
    if schema == VDPP_ZC_CALC_SCHEMA:
        interpolation = dataset("cfd_interpolation_samples", "<f8")
        interpolation.attrs["unit"] = "ADC samples (2 ns/sample)"
        interpolation.attrs["meaning"] = (
            "signed fractional-sample CFD term; reconstruct event time with the "
            "named client record schema"
        )
        dataset("cfd_valid", "?")


def _write_batch(h5: h5py.File, rows: slice, batch: np.ndarray, header: FileHeader) -> None:
    if header["frame_samples"]:
        h5["timestamps"][rows] = batch["timestamp"]
        h5["waveforms"][rows] = batch["samples"]
        return
    h5["events"][rows] = batch
    h5["timestamp"][rows] = batch["timestamp"]
    if header["version"] == FILE_VERSION:
        h5["energy"][rows] = batch["energy"]
        h5["psd_zc"][rows] = (batch["zc_offset"].astype(np.float64)
                              + batch["zc_estimation"].view(np.int16) / 2**14)
        return
    for name in ("charge_energy", "trapezoid_energy"):
        h5[name][rows] = batch[name]
    if "cfd_valid" in h5:
        h5["cfd_interpolation_samples"][rows] = cfd_interpolation_samples(batch)
        h5["cfd_valid"][rows] = cfd_valid(batch)


_BATCH_BYTES = 4 * 1024 * 1024


def convert_binary_to_hdf5(
    src: Path, dst: Path, *, scope: bool | None = None,
    progress: Callable[[int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[str, int]:
    """Stream a single pass, hashing the exact bytes copied to the output."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve() or (dst.exists() and src.samefile(dst)):
        raise ValueError("Source and destination must be different files")
    if dst.exists():
        raise FileExistsError("Destination already exists. Choose a new HDF5 filename.")

    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise ConversionCancelledError()

    check_cancelled()
    with src.open("rb") as source:
        initial = os.fstat(source.fileno())
        header = read_file_header(source)
        waveform = bool(header["frame_samples"])
        if scope is not None and waveform != scope:
            raise ValueError("NDMA file contains the wrong measurement type")
        payload = initial.st_size - FILE_HEADER_STRUCT.size
        dtype, alignment = ndma_layout(header, payload)
        count = payload // dtype.itemsize
        metadata = None
        if header["version"] == IIO_LM_FILE_VERSION:
            metadata = read_capture_sidecar(src)
            if metadata is not None:
                validate_capture_geometry(metadata, header["channel"], count)

        step = max(1, _BATCH_BYTES // alignment) * alignment
        source.seek(0)
        digest = hashlib.sha256(source.read(FILE_HEADER_STRUCT.size))
        last = -1
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False, suffix=".h5.tmp") as temp:
            temporary = Path(temp.name)
        try:
            with h5py.File(temporary, "w") as h5:
                h5.attrs["source_file"] = str(src)
                _prepare_output(h5, header, dtype, count, metadata)
                for offset in range(0, payload, step):
                    check_cancelled()
                    size = min(step, payload - offset)
                    raw = source.read(size)
                    if len(raw) != size:
                        raise ValueError("Source ended during conversion")
                    digest.update(raw)
                    batch = np.frombuffer(raw, dtype=dtype)
                    start = offset // dtype.itemsize
                    _write_batch(h5, slice(start, start + len(batch)), batch, header)
                    percent = (offset + size) * 99 // payload
                    if progress is not None and percent != last:
                        progress(percent)
                        last = percent
                if metadata is not None and metadata.get("capture_sha256") != digest.hexdigest():
                    raise ValueError("Capture SHA-256 does not match its metadata sidecar")
                h5.attrs["source_sha256"] = digest.hexdigest()
                config = src.with_suffix(".yaml")
                if config.is_file():
                    h5.create_dataset("configuration_yaml", data=config.read_text(encoding="utf-8"))
            check_cancelled()
            final = src.stat()
            if (not os.path.samestat(initial, final) or initial.st_size != final.st_size
                    or initial.st_mtime_ns != final.st_mtime_ns):
                raise ValueError("Source changed during conversion")
            # Publish only a closed, verified file. Exclusive linking prevents a
            # second converter from replacing a concurrently created destination.
            if os.name == "nt":
                temporary.rename(dst)  # On Windows rename never replaces a file.
            else:
                os.link(temporary, dst)
        finally:
            temporary.unlink(missing_ok=True)
    if progress is not None:
        progress(100)
    return ("scope" if waveform else "listmode"), count


def convert_listmode(src: Path, dst: Path) -> int:
    return convert_binary_to_hdf5(src, dst, scope=False)[1]


def convert_scope(src: Path, dst: Path) -> int:
    return convert_binary_to_hdf5(src, dst, scope=True)[1]
