# Nuclear Lab Digitizer — Community Edition

A desktop application for the Eastern Wall Technologies Digitizer 4.0, with
live Scope waveforms, MCA spectra, PSD, recording, and offline analysis.

## Install the IIO dependency

Both the release app and source installation need the **native libiio 0.x
runtime** on your computer.

**Windows:** Download [Analog Devices libiio v0.26](https://github.com/analogdevicesinc/libiio/releases/tag/v0.26),
install `libiio-0.26.ga0eca0d2-setup.exe`, then restart the app if it was open.

**Ubuntu / LMDE 7 (Debian 13):** Install the IIO runtime
([Ubuntu](https://packages.ubuntu.com/noble/libiio0),
[Debian 13](https://packages.debian.org/trixie/libiio0)) and command-line tools:

```bash
sudo apt update
sudo apt install libiio0 libiio-utils
```

## Run the app

### From a release

Download the package for your system from [GitHub Releases](https://github.com/nucliflare/nlab-digitizer-community/releases/latest).
A separate Python installation is unnecessary.

- **Windows:** Extract `nlab-windows.zip` and open `nlab.exe`.
- **Ubuntu:** Extract and launch from a terminal:

  ```bash
  tar -xzf nlab-ubuntu.tar.gz
  chmod +x nlab
  ./nlab
  ```

- **LMDE 7 / Debian 13 (x86_64):** Extract and launch from a terminal:

  ```bash
  tar -xzf nlab-lmde7-x86_64.tar.gz
  chmod +x nlab
  ./nlab
  ```

### From source

Install Git, Python **3.12**, and [uv](https://github.com/astral-sh/uv), then run:

```bash
git clone https://github.com/nucliflare/nlab-digitizer-community.git
cd nlab-digitizer-community
uv sync --locked
uv run python scripts/build_ui.py
uv run nlab
```

Generate the UI files after a fresh clone or changes to the forms/resources.
For subsequent launches, run `uv run nlab` from the project directory.

**Settings > General Settings** lists its categories on the left (Appearance, Scope
display, Acquisition and monitoring, Acquisition files, Coincidence, Configuration
persistence). **OK** applies the changes made on every page.

Choose the interface theme under **Settings > General Settings > Appearance**:
**EWT light** (default), **EWT dark** or **Classic** (the platform's native style and
the original colours). The choice applies the next time the application starts;
`NLAB_THEME=light|dark|classic` overrides it for one launch.

## Connect a digitizer

1. Connect your computer and digitizer to the same network or use the board's
   USB network connection.
2. In the startup dialog, choose a scanned entry such as
   `nucliflare-xxxxx.local (192.168.10.128)`, or enter the board's IP manually.
3. Keep port **30431** unless your board uses a different port, select its
   channel count, and click **Connect**.

Choose **Offline / Replay Mode** to explore analysis tools without a board.
Use **Connection → Connect…** when you want to connect later.

**Reconnect Device** stops measurements and commands each reconnected HV
channel OFF. This also applies to channels reopened before a later step fails.
If the PSU shows an unconfirmed OFF, retry OFF and check the readback. A zero
command does not establish that the module has discharged. Only an explicit
**ON** re-enables output after OFF.

When loading hardware settings, match the saved board addresses, ports and
channel order. The application checks channel settings before starting writes.
If a device fails during a write, check the earlier channels before retrying.

For connected Modbus devices, **External** groups editable registers under
**Settings** and live readings under **Telemetry**. Select **Plot** beside
a reading to add it to the trend chart. The tables display °C, mV/°C and
µA while recordings retain the original register unit strings.

## Start Scope and MCA

### View pulses with Scope

1. Open **Scope** and select your channel.
2. With acquisition stopped and **Record DMA frames** unchecked, run
   **Auto Setup**. Check its result, the signal polarity, and trigger settings.
3. Click **Start** to view waveforms and **Stop** to finish.

After **Auto Setup**, look below the Scope plot for the last survey and below
the same channel's **MCA** plots for suggestions. The survey reuses 8 ns
viewer points. It estimates the leading edge and, when repeatable, a single
exponential decay. For large, fast pulses it can suggest comparing two
**CFD → TW low** values. For shaped triggers it can estimate a **PZC coeff**
for the current F delay. Auto Setup still adjusts Scope only. Stop acquisition
before trying one MCA change at a time. Repeat the survey if the input changes.

**View → Scope Signal Bounds** toggles the dashed outline on all Scope channels.
It is on by default. Raw and Persistence show the ADC limits (−32,768 to
+32,752 raw) and the interval from zero to the end of the configured frame.
Replay uses the recorded frame duration. The application remembers this choice
between sessions and includes it in saved YAML settings.

In the raw view, drag a trace vertically to adjust the DAC baseline. Scope
applies the change once on release. The preview uses the channel sensitivity
measured by **Auto Setup** even if it later finds no pulse. Until then, the
preview uses an approximate sensitivity.

Enable **Trigger → Move threshold with trace** to move the trigger level with
the waveform. This per-channel option starts off and applies to level and edge
triggers. The threshold stops at its limit even if the DAC can move farther.
**Preview** warns of clipping during a drag. **ADC saturation** means a displayed
sample reached a converter limit. Use **Periodic** to adjust the baseline if
the current threshold prevents new captures.

To check the baseline for noise and interference lines, select the **Periodic**
trigger and turn on **View → Scope Noise Spectrum**. It averages the power
spectrum of the received frames below the Scope plot, in ADC codes. A Scope frame
is short, so it cannot resolve mains or supply ripple: the finest bin spacing is
about 61 kHz. This is software analysis that has not yet been validated on live
hardware.

### Collect a spectrum with MCA

1. Open **MCA** for the same channel, with **Record list-mode DMA** unchecked.
2. Load a known configuration or set the pulse polarity, trigger threshold,
   shaping, and binning for your detector.
3. Click **Start** to accumulate a spectrum and **Stop** to finish.

For a first measurement, use the live viewers before enabling DMA recording.
DMA capture (Scope waveforms, Current periodic sums and MCA list mode) runs in
its own background process. Exact analysis can still slow acquisition if its
queue fills. Over a network connection the Scope and list-mode readers ask the
board for up to 64
complete frames at a time and keep the next request waiting. If the
application closes unexpectedly during a capture, that process still stops the
acquisition and completes the file. **Stop** keeps receiving the frames the
hardware had already accepted until the stream goes quiet, so a recording keeps its
tail; data left over from an interrupted earlier session is detected and discarded
at the start of the next one.

The **Current** waveform overview draws peaks and troughs for dense live data.
Zoom in or stop to see every sample in the retained fragments. This changes
only drawing. Watch the skipped-period count as well as the received frame rate.

Current periodic sums record to a compact binary `.bin` file (default) or to
HDF5 (`.h5`), in the measurement folder from General Settings. Leave the
filename blank for `ch0_current_<timestamp>.bin` on Start, or enter your own
name or path. Saving runs in the background and asks before
replacing an existing file. **Time [s]** stops a Current acquisition after that
many seconds; 0 runs until **Stop**.

A name you choose for a Scope DMA, MCA list-mode or Current sum recording is used
as given. To add the start time to it as well, check **Settings > General Settings >
Acquisition files > Add the start time to chosen file names**: `detector.bin` then
records as `detector_20261123_101500.bin`, and an existing file is never replaced.
In a series the run number follows the time (`detector_20261123_101500_001.bin`).

Keep the YAML and JSON files with each binary recording. Use **File → Convert
Binary to HDF5** to convert in the background. Choose a new destination. You
can cancel the operation without publishing a partial HDF5 file.

During list-mode DMA, hidden MCA histograms are read at most once per second
while counters and completion checks keep their normal cadence. Showing the
histogram or recording a session restores the full polling rate. The hidden
histogram gets a final readout when the measurement stops.

The **MCA** footer highlights overrange, pile-up, energy estimation errors,
throughput errors and reported event losses from the existing counter polls.
Use the counters and the final recording continuity result together. A zero
dead-time readout alone cannot establish that every pulse was recorded.

After **Stop**, hover over the MCA run status to inspect the longest frame
wait and the longest gap between reads. The first wait for data and the STOP
drain are excluded. Frame waits include time without a trigger. The 5 ms
counts help locate pauses and do not determine continuity.

For file recordings, the adjacent `.run.json` contains the same diagnostics.
`refill_timing` uses the host's monotonic `perf_counter_ns` clock. Frame
numbers start at one before START filtering. `writer_queue` samples the file
queue every 64 frames and also counts full-queue timeouts. `preview_queue`
tracks the reader's outgoing display queue when enabled. The PSD view has
its own drop counter. Check producer loss (`list_deadtime_raw` compared with
its pre-arm value) separately from completed and received frames. Every
completed frame can arrive even when the producer had to drop events.

Live coincidence analysis processes queued events independently of the 10 Hz
display updates. Open **Energy matrix** to draw the latest full matrix.
Live count axes leave headroom so small increases keep the scale steady.
Manual zoom remains available. After Stop, wait for **Drained** before using
the final result.

In **Coincidence → Timing and spectra**, hover over the delay histogram or
either energy spectrum and press **L** to toggle logarithmic counts for that
plot. The horizontal zoom stays in place. Press **L** again to return to linear.

Under **Settings > General Settings > Coincidence**, enable **Filter out events
without ZC correction** to skip events with `zc_offset = 0` on either channel
before CFD fine pairing. The filter defaults to off. Changing it during a live
CFD run resets the coincidence analysis. Coarse timing and raw list-mode
recordings are unaffected.

On the same page, **Fit Gaussian Y0 offset** estimates a constant background
in counts per bin by default. Clear it to fix the background at zero.
Changing Y0 refits the existing CFD timing histogram without clearing counts.
The footer shows the background and the reduced chi-square.

In **CFD fine** mode, **CFD after ROI** shows each channel's fraction of
events with a usable fine time before the optional zero-offset cut. Hover
for the counts. A warning appears below 50% after at least 100 candidates.
For ordinary **AND**, **Paired after cuts** counts each surviving event
with at least one prompt partner once. Both percentages describe recorded
events. Measuring true pair efficiency requires a known input sequence.

The timing footer flags a narrow peak near the gate edge or a shift of about
one 8 ns tick between comparable live runs. Check common START, the source
and the input paths before changing calibration. Replay uses recorded events
and stays separate from the live reference.

**Coincidence** excludes the initial list-mode START record from event
selection on each channel, including during replay. The recorded data retain
the marker. This prevents a false pair at zero delay in a shared-start run.
Replay respects the recorded MCA region visibility. A hidden energy region
leaves the full range available for coincidence analysis.

**Session Recording** writes groups of Scope frames and MCA event batches to
`streams.h5` in the background. Replay keeps each frame and batch with its
original arrival time. If the session falls behind, `manifest.json` marks it
invalid. Look up the corresponding `integrity_reasons` key in `stream_counts`
for the number of dropped Scope frames or MCA records per channel. Check the
separate binary capture's continuity independently.

**Stop Session Recording** detaches the recorder from incoming data and lets
the writer finish the session in the background. Wait for the finalization
message before moving the folder, starting a new session or opening replay.

When opening a session, the progress window shows file verification and MCA
spectrum reconstruction. **Cancel** keeps the current replay open. A failed
integrity check also leaves the current replay in place.

On a connected board, leaving replay resumes previously active background
polling. Closing the window or reconnecting cancels any pending restarts.
Start a new measurement explicitly when you are ready.

### Repeat a measurement

Check **Settings → Enable Series** to enable **Repeats** in Scope, MCA and Current.
Set **Time [s]** above 0 and the number of runs, then click **Start** once: each
run stops on its time limit, and the next starts after the previous one has fully
stopped (including the DMA drain). **Stop**, an error or a lost connection ends the
series. While the option is checked, recordings keep one name with a run number,
such as `run_001.bin`, `run_002.bin`: the file you chose, or the generated default.
Existing files are never replaced. Each MCA run also saves its spectrum as a CSV
with the same name, for example `run_001.csv`; with **Record list-mode DMA**
checked, every run also writes its own complete list-mode file beside it
(`run_001.bin`, `run_002.bin`, …).

The [acquisition guide](https://github.com/nucliflare/nlab-digitizer-community/wiki/acquisition_workflows)
covers recording and advanced workflows.

### Measure DMA throughput from source

Use an idle channel and replace the example IP with your board's address.
**MCA START resets the previous accumulation.** Configure MCA for your signal
first. The Scope tool temporarily selects periodic capture and restores its
settings on exit. Both commands use channel 0 by default.

```bash
uv run python examples/current_monitor_dma_diagnostic.py --host 192.168.10.128 --duration-s 30
uv run python examples/mca_listmode_dma_diagnostic.py --host 192.168.10.128 --duration-s 30 --output run.bin
```

- Repeat Scope with `--render-fps 10` to measure the Current widget. Compare
  `grid_payload_MB_s` with `nominal_payload_MB_s` and check `skipped_opportunities`.
  The grid rate needs at least two frames and valid timestamp intervals.
- Repeat MCA with a new filename and `--render-psd` to include live PSD. Enable
  Charge Comparison first. Check `continuity_valid`, the change in
  `list_deadtime_raw` and any `preview_drops` separately. The tool verifies the
  closed file against its sidecar and SHA-256. Omit `--output` for online only.

Both widgets render offscreen by default. Allow time for STOP to drain the
remaining frames. For a 30-minute test use `--duration-s 1800` and check free
space first. A 32 MB/s recording needs about 58 GB.

#### Compare with a controlled pulse source

On the DT5810 bench, OUT1 feeds CH0 and OUT2 feeds CH1. Check that the outputs
are idle and the levels suit the inputs. Use the remote client's
`throughput.yaml` for OUT1 or `coincidence_pair.yaml` with
`correlation.mode=DISABLED` for independent channels. For the short negative
pulse test set `output.invert=true`, `energy.energy_volts=0.3`,
`shape.rise_time=8` and `shape.fall_time=40` on each active channel.
The reference MCA setup uses negative polarity, CR2-RC2 triggering with
`trigger_level_raw=-720`, 128 samples per frame, 32 pretrigger samples and a
44-sample Charge Comparison window. Check the threshold for your input gain.

1. Select `time.mode=CONSTANT` and set `time.rate_hz`. Program the generator
   with a short, count-limited run before arming MCA. Check the active outputs
   and settings, then stop them.
2. Start session recording and arm list mode with binary recording. Once all
   readers are ready, run the preloaded signal for a fixed time. Save each
   output's final report before stopping it. Discard runs with `usable=false`.
3. Stop acquisition and let DMA drain before stopping the session. Compare
   `emitted_events` with the stopped histogram integral. For transport, check
   the continuity diagnostics and compare the HDF5 events with the NDMA payload
   after the header. A frame can include control records and padding.
4. Repeat with `time.mode=POISSON` at the same rate to test short pulse
   intervals. Keep the two results separate. A histogram deficit alone cannot
   establish a transport loss. Repeat with list mode off to isolate MCA
   counting. If you vary the MCA frame length, check the peak position and
   shape as well as the count before using a shorter frame.

## Reanalyze a coincidence measurement

Open **Tools → Coincidence Offline Workbench**. Choose **Open session YAML**
for a completed two-channel coincidence manifest with its channel files in
the same directory. Alternatively, choose **Open two channel files** and
select CH0 followed by CH1 from the same digitizer and acquisition. Keep the
configuration YAML and acquisition metadata beside NDMA v2 recordings.
Native list-mode HDF5 and ROOT are supported when they include the channel,
timestamp units, marker, both energies and both zero-crossing fields.

The workbench checks the channel order, available identities, completion
metadata and initial START records. It rejects conflicting session IDs and
known incomplete inputs. Review any warnings about unverified acquisition,
producer schema or missing settings before interpreting the result.
When there were several live settings changes, each offline calculation
uses one set of settings across the entire recording.

1. Review the initial result. Adjust the energy gates, event logic, time
   window, CH1 delay, timing mode, zero-offset filter, Gaussian background
   or random sidebands, then click **Recalculate**. CFD timing uses the
   corrections saved with each event. No waveforms or board access are needed.
2. Select **Energy matrix** to inspect the prompt, random or corrected
   matrix and drag the projection gates. **Export matrix** writes HDF5 or
   ROOT with the recorded settings, settings used for the displayed result,
   projection gates and timing fit when available.
3. Use **Restore recorded settings** and **Recalculate** to compare with
   the original configuration. Cancellation leaves the input files intact.

## Working with large captures and calibration data

- **Live PSD** accumulates at the selected resolution. Larger matrices use
  a peak-preserving preview during acquisition. Projections and ROI counts
  use the full matrix. Stopping restores the full image. If the display
  queue drops records, the live result is marked partial. Check the
  recording separately in PSD readback, which reports incomplete files
  and unverified completion.
- **Waveform Analysis** opens raw Scope NDMA and converted Scope HDF5.
  The reader checks frame geometry and the sample axis. It labels the
  legacy converter's 8 ns axis and uses the raw 2 ns sample spacing.
  Timestamp ticks remain 8 ns. Enable **Skip cluster index** before
  reconstruction to save memory. The histogram and statistics are unchanged.
  Rebuild with indexing enabled for waveform selection by cluster.
  Use **Waveform view** below the trace to switch between **Single** (edit gates),
  **Overlay** (50 consecutive events by default), **Persistence** (amplitude
  versus time, logarithmic counts), and **Statistics** (mean, median and
  P10–P90). Group views follow the active PSD selection or the current
  channel. **All** includes the entire group in Persistence and Statistics.
  **Align** keeps frame timing or sets time zero at the Short peak, an
  interpolated constant fraction or a fixed trigger level. Alignment is
  display-only and leaves PSD gates, original samples and exports intact.
  In **Pile-up**, put the first peak inside Short and extend Long past the
  second peak. **Set gates from frame** can estimate these shared gates
  from a representative waveform before selecting a PSD region.
  **Detect** scans the applied PSD selection or the channel
  with the current stride and event limit. The map shows peak separation
  Δt in ns against the second rise divided by the first amplitude (A₂/A₁).
  Select a region to inspect original frames, compare their waveforms or
  tag them together. **Export CSV** saves the current scan with automatic
  detections and manual tags in separate columns. Manual tags are held in
  memory until the file closes. The source recording stays unchanged.
- **MCA Energy Calibration → File → Save draft** stores the selected
  channel's spectra, processing settings, reference points, energy unit,
  model and centroid width in JSON. **Open draft** restores editable inputs
  on the same channel and recomputes fits. Review the fit and choose
  **Analysis → Apply calibration** when ready.
- **Dose Calibration Logger** records `mca_interval_status`, snapshot age,
  accumulation ID and reference changes. Use `mca_interval_s` for fresh
  count differences. A repeated snapshot is marked `stale` with blank
  differences. A fresh snapshot can have a measured difference of zero.
  Baselines, resets, missing data and discontinuities also leave differences
  blank. Timing for older snapshots without a readout time is unverified.
- Batch spectrum imports, PSD fits and report exports run in background
  jobs. The **File** menu converters keep the acquisition controls available.
  Starting another conversion brings the current job to the front.
  Cancelling waits for file cleanup.

## Help and examples

- **Built-in help:** Open **Help → User Guide…** for the searchable, offline
  parameter reference. Press **F1**, then click a control or label for its
  explanation; **Esc** exits help selection. Its **Files** topics describe the
  binary Scope waveform, MCA list-mode and Current sum formats byte by byte,
  with example Python readers.
- **[Use cases](https://github.com/nucliflare/nlab-digitizer-community/wiki/use_cases):**
  Find a workflow for calibration (including keVee Compton-edge calibration of
  organic scintillators), peak analysis, PSD, coincidence, or replay.
- **[Project wiki](https://github.com/nucliflare/nlab-digitizer-community/wiki):**
  Detailed setup, measurement guides, file formats, troubleshooting, and development.
- **[Changelog](CHANGELOG.md):** Release history and hardware-validation limitations.

[MIT license](LICENSE). Copyright © 2026 Eastern Wall Technologies, Sp. z o. o.
The Nuclear Lab Digitizer name and EWT logo are EWT trademarks.
