"""Background analysis of two independently recorded MCA list-mode streams."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace

from nlab.analysis.coincidence import (
    CoincidenceAnalyzer,
    CoincidencePeakFit,
    CoincidenceSettings,
    CoincidenceSnapshot,
    fit_coincidence_peak,
)
from nlab.hardware.digitizer.dma import McaEventBuffer
from nlab.hardware.digitizer.iio_listmode import concatenate_events

log = logging.getLogger(__name__)

# The Gaussian timing fit (scipy curve_fit) runs here, never on the GUI
# thread; while data streams it is refreshed at most this often.
_FIT_INTERVAL_S = 0.5
# Match the 100 ms GUI timer without slowing queue draining.
_PUBLISH_INTERVAL_S = 0.1


def _pair_mode(settings: CoincidenceSettings) -> bool:
    return settings.operator == "AND" and not (settings.not_ch0 or settings.not_ch1)


class CoincidenceAnalysisThread(threading.Thread):
    def __init__(
        self,
        ch0: McaEventBuffer,
        ch1: McaEventBuffer,
        settings: CoincidenceSettings,
    ) -> None:
        super().__init__(name="coincidence-analysis", daemon=False)
        self._buffers = (ch0, ch1)
        self._settings = settings
        self._analyzer = CoincidenceAnalyzer(settings)
        self._snapshot = self._analyzer.snapshot()
        self._timing_fit: CoincidencePeakFit | None = None
        self._fit_stale = False
        self._last_fit_s = float("-inf")
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._pending_settings: CoincidenceSettings | None = None
        self._error: str | None = None

    def request_settings(self, settings: CoincidenceSettings) -> None:
        """Begin a fresh analysis generation without altering raw recording."""
        with self._lock:
            self._pending_settings = settings
        for buffer in self._buffers:
            buffer.clear()

    def request_fit_y0(self, enabled: bool) -> None:
        """Invalidate only the fit, keeping both live queues and the histogram."""
        with self._lock:
            self._settings = replace(self._settings, fit_y0=enabled)
            if self._pending_settings is not None:
                self._pending_settings = replace(self._pending_settings, fit_y0=enabled)
            self._timing_fit = None
            self._fit_stale = True

    def refit_drained(self) -> None:
        """Run on a pool thread after STOP, when the final snapshot is immutable."""
        if not self.is_alive():
            self._refit(self._snapshot)

    def request_stop(self) -> None:
        self._stop_requested.set()

    def result(self) -> tuple[CoincidenceSnapshot, str | None]:
        with self._lock:
            return self._snapshot, self._error

    def timing_fit(self) -> CoincidencePeakFit | None:
        """Latest timing fit (pair mode only); may trail the snapshot by one interval."""
        with self._lock:
            return self._timing_fit

    def _refit(self, snapshot: CoincidenceSnapshot) -> None:
        with self._lock:
            settings = self._settings
            self._fit_stale = False
        fit: CoincidencePeakFit | None = None
        if _pair_mode(settings):
            try:
                fit = fit_coincidence_peak(snapshot.delay_counts, settings)
            except Exception:
                log.exception("Coincidence timing fit failed")
        with self._lock:
            # A switch made during curve_fit supersedes the in-flight model.
            if settings is self._settings:
                self._last_fit_s = time.monotonic()
                self._timing_fit = fit

    def run(self) -> None:
        dirty = False
        next_publish = float("-inf")
        try:
            while True:
                with self._lock:
                    settings = self._pending_settings
                    self._pending_settings = None
                    if settings is not None:
                        self._settings = settings
                        self._timing_fit = None
                if settings is not None:
                    self._analyzer = CoincidenceAnalyzer(settings)
                cycle_start = time.monotonic()
                batches = [buffer.drain() for buffer in self._buffers]
                changed = settings is not None or any(
                    channel_batches for channel_batches, _ in batches
                )
                for channel, (_, dropped) in enumerate(batches):
                    if dropped:
                        raise RuntimeError(
                            f"channel {channel} live queue dropped {dropped} records; "
                            "coincidence results are invalid"
                        )
                # Amortize per-frame searches and alternate lanes so neither
                # grows a large unresolved prefix during a busy queue drain.
                if _pair_mode(self._settings):
                    for index in range(0, max(len(data) for data, _ in batches), 8):
                        for channel, (data, _) in enumerate(batches):
                            part = data[index : index + 8]
                            if part:
                                self._analyzer.add_batch(channel, concatenate_events(part))
                else:
                    for channel, (data, _) in enumerate(batches):
                        for events in data:
                            self._analyzer.add_batch(channel, events)
                dirty |= changed
                if self._stop_requested.is_set() and not any(batch[0] for batch in batches):
                    self._analyzer.finish()
                    snapshot = self._analyzer.snapshot()
                    with self._lock:
                        self._snapshot = snapshot
                    self._refit(snapshot)
                    return
                if dirty and (settings is not None or time.monotonic() >= next_publish):
                    snapshot = self._analyzer.snapshot()
                    with self._lock:
                        self._snapshot = snapshot
                        self._fit_stale = True
                    dirty = False
                    next_publish = time.monotonic() + _PUBLISH_INTERVAL_S
                if self._fit_stale and time.monotonic() - self._last_fit_s >= _FIT_INTERVAL_S:
                    self._refit(self._snapshot)
                self._stop_requested.wait(max(0.0, cycle_start + 0.02 - time.monotonic()))
        except Exception as exc:
            log.exception("Coincidence analysis failed")
            with self._lock:
                self._error = str(exc)
