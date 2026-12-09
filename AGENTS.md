# AGENTS.md — nlab-community engineering guide

## Purpose

This file contains project-specific rules for changing the Digitizer 4.0 GUI and
hardware backends. Keep it short and durable. Release history, hardware inventories,
and one-off debugging transcripts belong in `CHANGELOG.md`, focused tests, or a dated
report rather than here.

The direct IIO backend is the only runtime implementation. The final gRPC/ZMQ version
is archived on the `grpc-final` branch for legacy firmware compatibility.

## Source of truth

- For driver registers, units, ranges, scan layouts, and lifecycle rules, the
  authoritative source is the corresponding PetaLinux repository revision.
- When driver work is requested, use the direct PetaLinux repository reference supplied
  by the maintainer. Do not recreate or depend on a copied driver-source snapshot in
  this repository.
- If a code comment disagrees with the driver, follow the driver and update the comment.
- Cite non-obvious driver behavior in comments or docstrings and distinguish clearly
  between source-derived behavior, unit-tested behavior, and live hardware validation.
- Never present generated or simulated output as a live hardware result.

## Relevant code

- `src/nlab/hardware/digitizer/backends/base.py`: backend interfaces.
- `src/nlab/hardware/digitizer/backends/iio_backend.py`: IIO Scope and MCA control,
  readout, and DMA lifecycle.
- `src/nlab/hardware/digitizer/backends/iio_ids_backend.py`: IIO HV/IDS and diagnostics.
- `src/nlab/hardware/digitizer/dma.py`: streamers and NDMA formats.
- `src/nlab/hardware/digitizer/iiod_stream.py`: batched remote READBUF transport.
- `src/nlab/workers/`: polling and DMA workers.
- `src/nlab/controllers/`: GUI coordination and acquisition state.
- `tests/test_iio_scope_dma.py` and `tests/test_iio_mca_dma.py`: focused IIO DMA coverage.

Scope, MCA configuration, histogram/debug readout, and IIO MCA list-mode userspace
support are implemented. Do not treat list-mode DMA as an outstanding implementation
task. Check `README.md` and `CHANGELOG.md` for current target-side limitations.

## Register and unit rules

- IIO sysfs attributes normally expose the user/physical value after the kernel has
  applied register encoding. Do not repeat the kernel's conversion in Python.
- Attributes explicitly named `*_raw` with a separate `*_scale` are the exception:
  apply the advertised scale in the caller when the public API requires a physical
  value.
- A get-after-set round trip cannot detect a symmetric double conversion. When adding
  or changing a field, compare it with the driver and test documented range boundaries.
- Resolve ambiguous legacy-to-IIO mappings by comparing semantics and valid ranges;
  never guess from similar names alone.
- If the hardware has no corresponding register, raise a clear `NotImplementedError`
  or preserve a deliberate software-only fallback. Never alias an unrelated statistic.
- Methods called unconditionally during controller construction must not raise. Trace
  controller initialization before making an existing method unsupported.

## Device discovery and threading

- Do not share one `iio.Context` across GUI, polling, and blocking DMA threads. Each
  background activity needs its own context and device handles.
- Scope, input-filter, pulse-processor and list-mode drivers all expose `channel_index`
  (scope and input filter since PetaLinux `03f312d`); select every per-channel device by
  it. A partial, duplicate or invalid identity is an error. Sorted `iio:deviceN` order is
  only the fallback for older images whose drivers lack it on every instance; sorting is
  deterministic but does not prove physical channel identity, so verify A/B mapping
  after firmware or device-tree changes on such images.
- Reduce cross-thread exceptions to scalar error data. Retaining exception tracebacks
  can keep native IIO buffers alive unexpectedly.

## DMA invariants

For both Scope and MCA DMA:

1. Stop the acquisition core before creating or arming the IIO buffer.
2. Configure scan elements and validate the advertised geometry.
3. Start the first blocking refill on the DMA thread before enabling acquisition.
4. Accept only complete frames. Never append partial frames to an NDMA file.
5. Stop the acquisition core before draining or closing the buffer.
6. Cancel or drain the reader, wait for its thread to finish, explicitly destroy the
   native buffer, and wait for the hardware ownership gates to clear.

Additional rules:

- Scope waveform, periodic-sum and MCA list-mode DMA run each session in a spawned
  reader process (`reader_process.py`, `scope_process.py`, `listmode_process.py`) so
  GUI work cannot starve them of the interpreter lock. The child owns the buffer,
  contexts and capture file. Keep it free of Qt imports, stop it only through its
  control pipe (never terminate it), and mirror its final fault latch into the
  GUI-side backend. Exact GUI-side analyses (Current accumulator, sum analysis) get a
  lossless, backpressured queue; display-only consumers a bounded one with drops counted.
- Never write `dma_enable` or list-buffer ownership gates directly; buffer callbacks own
  those gates.
- Do not rely on Python destructors for native buffer cleanup.
- Persistent `EINVAL` or `EIO` ends and latches a session. Require the existing recovery
  acknowledgement before rearming rather than recreating a buffer mid-file.
- Use complete advertised Scope geometry: raw waveform, mean4, and periodic-sum
  layouts differ. Mode 5 is structured 4096-byte data / 2048 IIO scans with zero
  waveform samples/decimation; never route it into waveform consumers or NDMA v1.
- Healthy sum STOP drains through a terminal timeout with pending/invalid status
  clear before close. Poison requires reboot, not recovery acknowledgement.
- STOP closes admission only (PetaLinux `cde5fe1` user-api.md "STOP semantics").
  Waveform Scope and list mode keep their reader after `enable=0` until no frame
  has arrived for a bounded idle interval and publish that tail; never cancel a
  reader on a fixed short grace. Keep every transport timeout longer than the idle
  interval, or a timeout ends the drain early.
- Data left in the cores by an undrained close reaches the next session (X2). Scope
  discards frames that complete before its `enable=1`; list mode discards frames
  before the session's START record (zero payload, timestamp 1; its marker can carry
  the logic-input bits 0x40/0x80) and fails continuity when START is not record 0.
  `list_deadtime_raw` survives arm/START (L2): judge loss against the value read
  before arm.
- Remote Scope and list-mode DMA (`iiod_stream.py`) keep one READBUF queued behind
  the batch being read. At a batch boundary iiod stops draining the kernel queue
  until the next request arrives; do not return to request-after-batch. Keep the
  live sum display from repainting unchanged snapshots: GUI CPU starves the reader
  process on laptops and shows up as missed windows at those boundaries.
- A server `-110` ends only its READBUF: Scope ends the session on it (the sum
  drain's end proof), list mode keeps waiting for a trigger. iiod applies `TIMEOUT`
  to one context shared by every client; never send `TIMEOUT 0` from a remote client.
- Current MCA list mode transports one unchanged 16 KiB frame containing 1024 opaque
  16-byte records. Keep the IIO record layout distinct from the same-sized legacy NDMA
  v1 event record and preserve the NDMA version distinction.
- Save the driver's `record_schema`/`record_schema_source` with every capture. A
  declared identifier selects a decoder only if nlab supports it, otherwise raw
  capture only; `unknown` keeps the version-based default, labelled unverified.
  Never infer a schema from IP or pulse versions beyond that existing default.

## HV control

- HV OFF latches under the backend state lock before any I/O and commands DAC raw 0
  without a temperature read; polls, edits and loaded settings must not drive the
  output until an explicit ON. OFF is a zero command, not proof of discharge: the
  Hamamatsu modules keep their unswitched 12 V feed, and `pwr_0_en`/`pwr_1_en`
  switch head rails, not HV.
- Opening the PSU panel or loading settings writes no HV output state. Keep the
  requested setpoint separate from the ADC readback.
- Probe compensation reads only the channel's `cha_temp`/`chb_temp` TMP117. Never
  substitute `HAT_temp`, the MCP3564 die sensor or the ADS5407 code; a failed probe
  read applies no new correction.

## MCA configuration and snapshots

- Pulse-processor measurement-configuration writes are rejected while acquisition or
  list DMA owns the core. GUI edits during non-DMA measurements use serialized
  stop/configure/start, including ABI2; START resets accumulation. List DMA locks
  settings through buffer close. Failed writes stay stopped. STOP does not provide
  the deferred A07 downstream-completion fence.
- Discover parameter ABI2 and adc_samples, validate a complete native candidate,
  then acknowledge 2 while stopped/list-closed before configuration or arm.
  Never infer old preset semantics or repeat kernel register encoding.
- Debug-memory selectors are viewer muxes, explicitly exempt in
  `vdpp-pulse-processor.c` (`pp_field_store()`, PetaLinux `167e90f`). Write them
  directly during acquisition or DMA; never restart accumulation for debug routing.
  Keep replay and connection-loss protection.
- Shared START disable selects external bypass, not STOP. Change routing only
  with both MCAs stopped/list-closed; arm both readers/cores before asserting HIGH.
- Do not reconfigure the MCA during list-mode DMA; that requires the complete worker
  stop/drain/close/rearm lifecycle.
- Preserve support for both the current split histogram attributes and the earlier
  monolithic histogram attribute.
- Large binary IIO attributes may include one verified trailing NUL from transport.
  Remove only that final terminator; embedded zero bytes are valid payload.
- Histogram chunks are read sequentially and are not an atomic snapshot while running.

## Local verification

Install the locked development environment with:

```bash
uv sync --locked --extra dev
```

Generated Qt modules are intentionally untracked. Regenerate them when their source
forms or resource files change:

```bash
python scripts/build_ui.py
```

Run tests with an offscreen Qt platform in headless environments:

```bash
QT_QPA_PLATFORM=offscreen uv run pytest
```

On PowerShell, set `$env:QT_QPA_PLATFORM = "offscreen"` before running pytest.

`uv run ruff check .` and `uv run mypy src/nlab` (strict) pass and are blocking in GitHub
CI; keep them clean. Generated `src/nlab/ui/` modules and the captured walkthrough
notebooks' style are excluded in `pyproject.toml`. Fix new findings in the code you touch
rather than adding `# type: ignore` or `noqa`, and keep unrelated cleanups out of feature
changes.

## Live hardware verification

- Do not perform hardware writes unless the task explicitly includes live testing.
- Begin with read-only discovery using `iio_info -u "ip:<host>:30431"` and verify device
  names, IP versions, geometry, and channel identity.
- Always stop an armed Scope or MCA in a `finally` block and close the `Digitizer`.
  A crashed script can leave `enable=1` and make the next configuration write fail with
  `EBUSY`.
- Test changed register mappings at documented range boundaries, not only typical values.
- Execute walkthrough notebooks in place; do not hand-edit captured outputs. Inspect the
  resulting diff and confirm the final cells leave acquisition stopped.
- Record the firmware/IP version, endpoint, channel, and whether an official libiio tool
  independently reproduced a transport failure.

## Known target limitations

- Superseded five-channel `vdpp_lm_frame` firmware fails buffer allocation with target
  `EINVAL`. The current client expects the `opaque[16]` ABI; do not alter frame geometry
  or request partial scan masks as a workaround.
- Sustained Scope DMA can expose target-side Xilinx VDMA `DMA_INT_ERR` and
  `EOF_EARLY_ERR`. Preserve complete-frame validation, gate cleanup, and recovery
  acknowledgement; the Python client cannot repair a driver/FPGA fault.

## Completion checklist

- Preserve public IIO and controller behavior unless the task explicitly changes it.
- Add or update focused tests for lifecycle, format, or settings changes.
- Verify no generated artifacts, captures, audit reports, or build outputs are staged.
- Update `README.md` for user-facing behavior and `CHANGELOG.md` for release-visible
  changes.
- State exactly what was tested locally, what was tested live, and what remains
  source-derived or unverified.


## Code Review Rules

Apply when reviewing a diff. Report only findings with a concrete failure scenario,
and name the section of this file a finding relies on.

- P0: drives HV output without an explicit ON; writes `dma_enable` or list-buffer
  gates directly; terminates a reader process instead of using its control pipe;
  appends partial frames; recreates a buffer mid-file after `EINVAL`/`EIO`.
- P1: breaks the DMA invariant order (steps 1–6); shares an `iio.Context` across
  threads; relies on destructors for native buffer cleanup; repeats kernel register
  encoding or skips `*_scale` on `*_raw`; selects per-channel devices by sorted order
  where `channel_index` exists; makes a method called during controller construction raise.
- P1: changes NDMA versions, the list-mode record layout, saved `record_schema`, or
  public IIO/controller behavior when that is not the stated purpose of the change.
- P2: lifecycle, format or settings change without a focused test; a transport
  timeout not longer than the drain idle interval; exception tracebacks retained
  across threads; Qt imports reachable from reader-process modules.
- Flag new claims about driver behavior that cite no PetaLinux revision.
- Do not report style enforced by ruff/mypy, generated `src/nlab/ui/` modules, or
  captured notebook outputs.

## Refactoring

- A refactor preserves observable behavior. Bug fixes found during a refactor go in
  separate commits, each starting with a test that reproduces the bug.
- Never loosen, delete or regenerate test expectations to make a refactor pass; a
  changed expectation means the change is not a refactor.
- Moving code across the GUI/reader-process boundary or between threads, or reordering
  stop/drain/close steps or queue backpressure, is a behavior change, not a refactor.
