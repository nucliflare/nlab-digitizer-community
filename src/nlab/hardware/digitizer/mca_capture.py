"""Incremental, bounded-memory MCA list-mode file writers.

ROOT TTree output (Brun and Rademakers 1997) is written with Uproot
(Pivarski et al.).

References
----------
Brun, R., Rademakers, F. (1997). ROOT - an object oriented data analysis
    framework. Nucl. Instrum. Methods Phys. Res. A 389, 81-86.
    doi:10.1016/S0168-9002(97)00048-X
Pivarski, J., Schreiner, H., Hollands, A., et al. Uproot. Zenodo.
    doi:10.5281/zenodo.4340632 (all versions)
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from nlab.hardware.digitizer.iio_listmode import (
    IIO_LM_EVENT_DTYPE,
    VDPP_ZC_CALC_SCHEMA,
    concatenate_events,
    listmode_bytes,
)

log = logging.getLogger(__name__)


def zc_timing_units(schema: str) -> dict[str, object]:
    if schema != VDPP_ZC_CALC_SCHEMA:
        return {"interpretation": "unqualified; no physical correction units asserted"}
    return {
        "precedence": (
            "PSD (marker & 0x08), then CFD (marker & 0x02), otherwise no valid correction"
        ),
        "psd": {"unit_ns": 8, "offset": "whole beats", "fraction": "signed Q2.14 beat"},
        "cfd": {"unit_ns": 2, "offset": "whole ADC samples",
                "fraction": "signed Q2.14 ADC sample"},
        "psd_offset_integrity": "8-bit narrowing unresolved; physical timing unqualified",
    }


class McaWriterError(RuntimeError):
    """A scalar copy of a file worker error, without its native-resource traceback."""

    def __init__(self, message: str, number: int | None) -> None:
        super().__init__(message)
        self.errno = number


class McaDmaOutputMode(StrEnum):
    BINARY = "binary"
    ROOT = "root"
    HDF5 = "hdf5"
    ONLINE = "online"

    @property
    def extension(self) -> str:
        return {
            self.BINARY: ".bin",
            self.ROOT: ".root",
            self.HDF5: ".h5",
            self.ONLINE: "",
        }[self]


@dataclass(frozen=True)
class McaRunSummary:
    """Format-independent outcome of one MCA list-mode run.

    A successful legacy transport is *unverified*, not lossless: only the
    current IIO driver exposes completed-frame and list-deadtime counters.
    """

    channel: int
    mode: McaDmaOutputMode
    path: Path | None
    started_utc: str
    finished_utc: str
    duration_s: float
    records: int
    continuity: str
    diagnostics: dict[str, object]
    error: str | None = None
    metadata_error: str | None = None

    @property
    def rate_hz(self) -> float:
        return self.records / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def sidecar_path(self) -> Path | None:
        return self.path.with_suffix(".run.json") if self.path is not None else None

    def status_text(self) -> str:
        label = {"verified": "Verified", "invalid": "Incomplete", "unverified": "Unverified"}[
            self.continuity
        ]
        detail = f"{label}: {self.records:,} records, {self.rate_hz:,.0f}/s avg"
        dropped = int(str(self.diagnostics.get("list_deadtime_raw", 0)))
        before = self.diagnostics.get("list_deadtime_before_raw")
        fault = int(str(self.diagnostics.get("dma_fault", 0)))
        if dropped and before is not None and dropped == int(str(before)):
            # Carried over from an earlier session (L2), not lost in this one.
            detail += f"; earlier-session loss counter {dropped:,}"
        elif dropped:
            detail += f"; {dropped:,} dropped by list-mode producer"
        stale = int(str(self.diagnostics.get("stale_frames_discarded", 0) or 0))
        if stale:
            detail += f"; {stale} stale frame(s) from an earlier session discarded"
        if fault:
            detail += f"; DMA fault {fault}"
        completed = self.diagnostics.get("completed_frames")
        streamed = self.diagnostics.get("streamed_frames")
        if completed is not None and streamed is not None:
            received = int(str(streamed)) + stale
            if int(str(completed)) != received:
                detail += f"; frame mismatch {received}/{completed}"
        if self.error:
            detail += f"; {self.error}"
        if self.metadata_error:
            detail += f"; summary not saved: {self.metadata_error}"
        return detail

    def diagnostic_lines(self) -> list[str]:
        """Format host timings separately from continuity and target counters."""
        lines: list[str] = []
        details: list[str] = []
        saved = self.sidecar_path is not None and not self.metadata_error
        for name, value in self.diagnostics.items():
            if name == "refill_timing" and isinstance(value, dict):
                if value["frames"] >= 2:
                    for key, label in (
                        ("waiting", "Frame wait"), ("between_reads", "Between reads"),
                    ):
                        interval = value[key]
                        lines.append(
                            f"{label} max {interval['max_ns'] / 1e6:.2f} ms "
                            f"(frame {interval['frame']:,}), {interval['over_5ms']:,} over 5 ms"
                        )
                lines.append(f"Idle refill timeouts {value['idle_timeouts']:,}")
            elif name == "writer_queue" and isinstance(value, dict):
                lines.append(
                    f"File queue sampled peak {value['sampled_peak_frames']}/"
                    f"{value['capacity_frames']} frames, {value['put_timeouts']} enqueue timeouts"
                )
            elif name == "preview_queue" and isinstance(value, dict):
                lines.append(
                    f"Reader queue peak {value['peak_frames']}/{value['capacity_frames']} "
                    f"frames, {value['dropped_frames']:,} discarded from preview"
                )
            elif saved and name == "parameters":
                # The full register dump can fill a small screen on its own.
                continue
            elif saved and name == "producer_identity" and isinstance(value, dict):
                details.append(
                    f"Record schema {value.get('record_schema', 'unknown')} "
                    f"({value.get('record_schema_source', 'unknown')})"
                )
                if value.get("decoder_selection"):
                    details.append(str(value["decoder_selection"]))
            elif name in {"cleanup_errors", "acquisition_profile"} and not value:
                continue
            else:
                suffix = " (cumulative)" if name == "dma_error_count" else ""
                details.append(f"{name}{suffix}: {value}")
        return lines + details

    def write_sidecar(self) -> Path | None:
        """Save the same summary beside binary, HDF5, and ROOT captures.

        Online-only mode intentionally creates no file.
        """
        sidecar = self.sidecar_path
        if sidecar is None or self.path is None or not self.path.exists():
            return None
        document = {
            "format": "nlab-mca-run-summary-v1",
            "capture_file": self.path.name,
            "channel": self.channel,
            "output_mode": self.mode.value,
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "duration_s": self.duration_s,
            "records": self.records,
            "average_rate_hz": self.rate_hz,
            "continuity": self.continuity,
            "diagnostics": self.diagnostics,
            "error": self.error,
        }
        with sidecar.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, sort_keys=True)
            stream.write("\n")
        return sidecar


_CANONICAL_EVENT_DTYPE = np.dtype(
    [
        ("timestamp", "<u8"),
        ("long_gate", "<u2"),
        ("short_gate", "<u2"),
        ("marker", "u1"),
        ("zc_offset", "u1"),
        ("zc_estimation", "<i2"),
    ]
)
# A 16 KiB list-mode frame per batch bounds queued data to ~16 MiB per
# channel. This absorbs file-system stalls before the refill loop blocks.
_NO_EVENTS = np.empty(0, dtype=np.uint8)
_WRITER_QUEUE_BATCHES = 1024
_WRITER_DEPTH_INTERVAL = 64
# HDF5 chunk = 8192 canonical events = 128 KiB, a good compression/IO unit.
_HDF5_CHUNK_EVENTS = 8192
# Flush (HDF5 resize + SWMR metadata flush, or one ROOT basket) per 64 Ki
# events or once per second, whichever comes first. Bounded at ~1 MiB of
# pending events; live SWMR readers still see data within a second.
_STRUCTURED_FLUSH_EVENTS = 8 * _HDF5_CHUNK_EVENTS
_STRUCTURED_FLUSH_SECONDS = 1.0
_QUEUE_POLL_SECONDS = 0.05


def _canonical_events(events: np.ndarray) -> np.ndarray:
    names = events.dtype.names or ()
    converted = np.empty(len(events), dtype=_CANONICAL_EVENT_DTYPE)
    converted["timestamp"] = events["timestamp"]
    if {"energy", "short_energy"}.issubset(names):
        converted["long_gate"] = events["energy"]
        converted["short_gate"] = events["short_energy"]
    elif {"trapezoid_energy", "charge_energy"}.issubset(names):
        converted["long_gate"] = events["trapezoid_energy"]
        converted["short_gate"] = events["charge_energy"]
    else:
        raise ValueError(f"unsupported MCA event fields: {', '.join(names)}")
    if {"marker", "zc_offset", "zc_estimation"}.issubset(names):
        converted["marker"] = events["marker"]
        converted["zc_offset"] = events["zc_offset"]
        converted["zc_estimation"] = events["zc_estimation"].view(np.int16)
    else:
        converted["marker"] = 0
        converted["zc_offset"] = 0
        converted["zc_estimation"] = 0
    return converted


class _CaptureSink(ABC):
    @abstractmethod
    def append(self, raw: bytes, events: np.ndarray) -> None: ...

    @abstractmethod
    def close(self, complete: bool) -> None: ...


class _BinarySink(_CaptureSink):
    """Write header + raw frames and hash exactly those bytes as they pass.

    The file is opened with exclusive create, so the running digest equals
    the file content after a successful close; finishing a multi-GB capture
    no longer needs a second full read just to fill the sidecar checksum.
    """

    def __init__(self, path: Path, header: bytes) -> None:
        self._file = open(path, "xb", buffering=1024 * 1024)
        self._digest = hashlib.sha256()
        self._write(header)
        self._file.flush()

    def _write(self, data: bytes) -> None:
        written = self._file.write(data)
        if written != len(data):
            raise OSError(f"short MCA capture write: wrote {written} of {len(data)} bytes")
        self._digest.update(data)

    @property
    def sha256_hexdigest(self) -> str:
        return self._digest.hexdigest()

    def append(self, raw: bytes, events: np.ndarray) -> None:
        del events
        self._write(raw)

    def close(self, complete: bool) -> None:
        del complete
        self._file.close()


class _BufferedStructuredSink(_CaptureSink, ABC):
    def __init__(self) -> None:
        self._pending: list[np.ndarray] = []
        self._pending_events = 0
        self._last_flush = time.monotonic()

    def append(self, raw: bytes, events: np.ndarray) -> None:
        del raw
        canonical = _canonical_events(events)
        self._pending.append(canonical)
        self._pending_events += len(canonical)
        if (
            self._pending_events >= _STRUCTURED_FLUSH_EVENTS
            or time.monotonic() - self._last_flush >= _STRUCTURED_FLUSH_SECONDS
        ):
            self._flush_pending()

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        batch = concatenate_events(self._pending, _CANONICAL_EVENT_DTYPE)
        self._write_batch(batch)
        self._pending.clear()
        self._pending_events = 0
        self._last_flush = time.monotonic()

    @abstractmethod
    def _write_batch(self, events: np.ndarray) -> None: ...


class _Hdf5Sink(_BufferedStructuredSink):
    def __init__(
        self,
        path: Path,
        configuration_yaml: str,
        client_record_schema: str,
    ) -> None:
        super().__init__()
        import h5py

        self._file = h5py.File(path, "x", libver="latest")
        text_type = h5py.string_dtype(encoding="utf-8")
        self._file.create_dataset("configuration_yaml", data=configuration_yaml, dtype=text_type)
        self._events = self._file.create_dataset(
            "events",
            shape=(0,),
            maxshape=(None,),
            chunks=(_HDF5_CHUNK_EVENTS,),
            dtype=_CANONICAL_EVENT_DTYPE,
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )
        self._events.attrs["timestamp_unit"] = (
            "8 ns ticks" if client_record_schema == VDPP_ZC_CALC_SCHEMA
            else "unqualified raw uint64"
        )
        self._events.attrs["gate_unit"] = "raw uint16"
        self._events.attrs["client_record_schema"] = client_record_schema
        # PetaLinux c546f14 user-application-iio-audit U12: PSD takes
        # precedence and uses decimated beats; CFD uses original ADC samples.
        self._events.attrs["zc_offset_format"] = "unsigned uint8; marker-selected units"
        self._events.attrs["zc_estimation_format"] = "signed Q2.14; marker-selected units"
        self._events.attrs["zc_timing_units"] = json.dumps(zc_timing_units(client_record_schema))
        self._committed = self._file.create_dataset("committed_events", data=np.uint64(0))
        self._complete = self._file.create_dataset("capture_complete", data=np.bool_(False))
        self._file.attrs["format"] = "nlab-mca-listmode"
        self._file.attrs["format_version"] = 2
        self._file.swmr_mode = True
        self._count = 0

    def _write_batch(self, events: np.ndarray) -> None:
        new_count = self._count + len(events)
        self._events.resize((new_count,))
        self._events[self._count:new_count] = events
        self._events.flush()
        self._committed[()] = np.uint64(new_count)
        self._committed.flush()
        self._count = new_count

    def close(self, complete: bool) -> None:
        failure: BaseException | None = None
        try:
            self._flush_pending()
            self._complete[()] = np.bool_(complete)
            self._complete.flush()
            self._file.flush()
        except BaseException as exc:
            failure = exc
            try:
                self._complete[()] = np.bool_(False)
                self._complete.flush()
                self._file.flush()
            except Exception as cleanup:
                exc.add_note(f"Retracting capture completion: {cleanup}")
        finally:
            try:
                self._file.close()
            except BaseException as exc:
                if failure is None:
                    failure = exc
                else:
                    failure.add_note(f"File close: {exc}")
        if failure is not None:
            raise failure


class _RootSink(_BufferedStructuredSink):
    def __init__(
        self,
        path: Path,
        configuration_yaml: str,
        client_record_schema: str,
    ) -> None:
        super().__init__()
        try:
            import uproot
        except ImportError as exc:
            raise RuntimeError(
                "ROOT output requires the 'uproot' package; reinstall nlab with its "
                "current dependencies"
            ) from exc

        self._file = uproot.create(path)
        self._file["configuration_yaml"] = configuration_yaml
        self._file["event_schema"] = json.dumps({
            "client_record_schema": client_record_schema,
            "timestamp": ("uint64, 8 ns ticks" if client_record_schema == VDPP_ZC_CALC_SCHEMA
                          else "unqualified raw uint64"),
            "long_gate": "uint16, raw",
            "short_gate": "uint16, raw", "marker": "uint8",
            "zc_offset": "uint8, marker-selected units",
            "zc_estimation": "int16, signed Q2.14, marker-selected units",
            "zc_timing_units": zc_timing_units(client_record_schema),
        })
        self._tree = self._file.mktree(
            "events",
            {
                "timestamp": "uint64",
                "long_gate": "uint16",
                "short_gate": "uint16",
                "marker": "uint8",
                "zc_offset": "uint8",
                "zc_estimation": "int16",
            },
            title="NLab MCA list-mode events",
        )

    def _write_batch(self, events: np.ndarray) -> None:
        self._tree.extend(
            {
                "timestamp": events["timestamp"],
                "long_gate": events["long_gate"],
                "short_gate": events["short_gate"],
                "marker": events["marker"],
                "zc_offset": events["zc_offset"],
                "zc_estimation": events["zc_estimation"],
            }
        )

    def close(self, complete: bool) -> None:
        del complete
        try:
            self._flush_pending()
        finally:
            self._file.close()


class McaCaptureWriter:
    """Own a file sink on a dedicated thread with a bounded input queue."""

    def __init__(
        self,
        *,
        path: Path,
        mode: McaDmaOutputMode,
        configuration_yaml: str,
        binary_header: bytes,
        client_record_schema: str = VDPP_ZC_CALC_SCHEMA,
    ) -> None:
        if mode is McaDmaOutputMode.ONLINE:
            raise ValueError("online mode has no capture writer")
        self._path = path
        self._mode = mode
        self._configuration_yaml = configuration_yaml
        self._binary_header = binary_header
        self._client_record_schema = client_record_schema
        self._queue: queue.Queue[object] = queue.Queue(maxsize=_WRITER_QUEUE_BATCHES)
        self._submitted = 0
        self._queue_peak = 0
        self._queue_peak_ns = 0
        self._queue_timeouts = 0
        self._ready = threading.Event()
        self._done = threading.Event()
        self._error: tuple[int | None, str] | None = None
        self._binary_sha256: str | None = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"mca-{mode.value}-writer",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()
        try:
            self._raise_if_failed()
        except Exception:
            self._thread.join()
            raise

    def _make_sink(self) -> _CaptureSink:
        if self._mode is McaDmaOutputMode.BINARY:
            return _BinarySink(self._path, self._binary_header)
        if self._mode is McaDmaOutputMode.HDF5:
            return _Hdf5Sink(
                self._path,
                self._configuration_yaml,
                self._client_record_schema,
            )
        if self._mode is McaDmaOutputMode.ROOT:
            return _RootSink(
                self._path,
                self._configuration_yaml,
                self._client_record_schema,
            )
        raise AssertionError(f"unsupported MCA output mode {self._mode}")

    def _run(self) -> None:
        sink: _CaptureSink | None = None
        try:
            sink = self._make_sink()
            self._ready.set()
            complete = False
            while True:
                item = self._queue.get()
                if isinstance(item, _Finish):
                    complete = item.complete
                    break
                if not isinstance(item, _WriteBatch):
                    raise AssertionError(f"unexpected MCA writer item {item!r}")
                sink.append(item.raw, item.events)
            closing_sink = sink
            sink = None
            closing_sink.close(complete)
            if isinstance(closing_sink, _BinarySink):
                self._binary_sha256 = closing_sink.sha256_hexdigest
        except BaseException as exc:
            self._error = (getattr(exc, "errno", None), str(exc))
            log.error("MCA %s writer failed for %s: %s", self._mode.value, self._path, exc)
            if sink is not None:
                try:
                    sink.close(False)
                except BaseException as cleanup:
                    self._error = (self._error[0], f"{self._error[1]}; File cleanup: {cleanup}")
        finally:
            self._ready.set()
            self._done.set()

    def append(self, raw: bytes, events: np.ndarray) -> None:
        if self._mode is McaDmaOutputMode.BINARY:
            item = _WriteBatch(raw=raw, events=_NO_EVENTS)
        else:
            # Keep the writer independent of later caller mutations and reshapes.
            if events.dtype == IIO_LM_EVENT_DTYPE and events.ndim == 1:
                snapshot = np.frombuffer(listmode_bytes(events), dtype=IIO_LM_EVENT_DTYPE)
            else:
                snapshot = events.copy()
            item = _WriteBatch(raw=b"", events=snapshot)
        while True:
            self._raise_if_failed()
            try:
                self._queue.put(item, timeout=_QUEUE_POLL_SECONDS)
                # Sample occasionally to avoid taking the queue lock twice on every frame.
                self._submitted += 1
                if self._submitted % _WRITER_DEPTH_INTERVAL == 0:
                    self._observe_depth(self._queue.qsize())
                return
            except queue.Full:
                self._queue_timeouts += 1
                self._observe_depth(self._queue.maxsize)

    def _observe_depth(self, pending: int) -> None:
        if pending > self._queue_peak:
            self._queue_peak = pending
            self._queue_peak_ns = time.perf_counter_ns()

    def queue_diagnostics(self) -> dict[str, int] | None:
        """Approximate occupancy after enqueue, never used for flow control."""
        if self._submitted < _WRITER_DEPTH_INTERVAL and not self._queue_timeouts:
            return None
        return {
            "capacity_frames": self._queue.maxsize,
            "samples": self._submitted // _WRITER_DEPTH_INTERVAL,
            "sampled_peak_frames": self._queue_peak,
            "peak_ns": self._queue_peak_ns,
            "put_timeouts": self._queue_timeouts,
        }

    def close(self, *, complete: bool) -> None:
        try:
            if not self._done.is_set():
                while True:
                    self._raise_if_failed()
                    try:
                        self._queue.put(_Finish(complete), timeout=_QUEUE_POLL_SECONDS)
                        break
                    except queue.Full:
                        continue
                self._done.wait()
        finally:
            self._thread.join()
        self._raise_if_failed()

    @property
    def binary_sha256(self) -> str | None:
        """SHA-256 of a cleanly closed binary capture, else None."""
        return self._binary_sha256 if self._error is None else None

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            number, message = self._error
            raise McaWriterError(
                f"MCA {self._mode.value} writer failed for {self._path}: {message}", number
            ) from None


@dataclass(frozen=True)
class _WriteBatch:
    raw: bytes
    events: np.ndarray


@dataclass(frozen=True)
class _Finish:
    complete: bool
