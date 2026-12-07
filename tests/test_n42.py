from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from nlab.analysis.n42 import (
    N42ValidationError,
    export_n42_peak_fit,
    export_n42_spectrum,
    load_n42_spectra,
    validate_n42,
)
from nlab.analysis.peak_fitting import PeakFitSpec, fit_spectrum_peaks
from nlab.analysis.spectrum import (
    NormalizationMode,
    Spectrum,
    normalize_spectrum,
    rebin_spectrum,
    scale_spectrum,
)
from nlab.analysis.spectrum_io import export_spectrum_csv, load_csv_spectrum, load_spectra

N42 = "http://physics.nist.gov/N42/2011/N42"


def _document(*, boundaries: str | None = None) -> str:
    calibration = (
        f"<EnergyBoundaryValues>{boundaries}</EnergyBoundaryValues>"
        if boundaries is not None
        else "<CoefficientValues>0 2 0</CoefficientValues>"
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<RadInstrumentData xmlns="{N42}" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xsi:schemaLocation="{N42} https://invalid.example/never-fetch.xsd"
    n42DocUUID="12345678-1234-1234-1234-123456789abc"
    n42DocDateTime="2026-10-14T10:00:00Z">
  <RadInstrumentDataCreatorName>Test</RadInstrumentDataCreatorName>
  <RadInstrumentInformation id="Instrument-1">
    <RadInstrumentManufacturerName>Example</RadInstrumentManufacturerName>
    <RadInstrumentIdentifier>ABC</RadInstrumentIdentifier>
    <RadInstrumentModelName>Model</RadInstrumentModelName>
    <RadInstrumentClassCode>Other</RadInstrumentClassCode>
    <RadInstrumentVersion>
      <RadInstrumentComponentName>Software</RadInstrumentComponentName>
      <RadInstrumentComponentVersion>1.0</RadInstrumentComponentVersion>
    </RadInstrumentVersion>
  </RadInstrumentInformation>
  <RadDetectorInformation id="Detector-1">
    <RadDetectorName>Gamma input</RadDetectorName>
    <RadDetectorCategoryCode>Gamma</RadDetectorCategoryCode>
    <RadDetectorKindCode>NaI</RadDetectorKindCode>
  </RadDetectorInformation>
  <EnergyCalibration id="Calibration-1">{calibration}</EnergyCalibration>
  <RadMeasurement id="Measurement-1">
    <MeasurementClassCode>Foreground</MeasurementClassCode>
    <StartDateTime>2026-10-14T09:59:50Z</StartDateTime>
    <RealTimeDuration>PT10S</RealTimeDuration>
    <Spectrum id="Spectrum-1" energyCalibrationReference="Calibration-1"
        radDetectorInformationReference="Detector-1">
      <LiveTimeDuration>PT9.5S</LiveTimeDuration>
      <ChannelData compressionCode="CountedZeroes">0 2 5 0 1</ChannelData>
    </Spectrum>
    <Spectrum id="Spectrum-2" energyCalibrationReference="Calibration-1"
        radDetectorInformationReference="Detector-1">
      <LiveTimeDuration>PT9S</LiveTimeDuration>
      <ChannelData>1 2 3 4</ChannelData>
    </Spectrum>
  </RadMeasurement>
</RadInstrumentData>
"""


def _spectrum() -> Spectrum:
    channels = np.arange(128, dtype=np.float64)
    counts = 4.0 + 100.0 * np.exp(-0.5 * np.square((channels - 60.0) / 4.0))
    return Spectrum.create(
        label="calibrated spectrum",
        x=channels,
        counts=counts,
        source="mca",
        metadata={
            "elapsed_s": 10.0,
            "live_time_s": 9.5,
            "created_utc": "2026-10-14T09:59:50+00:00",
            "energy_calibration_coefficients_kev": [0.0, 2.0],
            "n42_instrument": {
                "manufacturer": "Eastern Wall Technologies",
                "model": "Nuclear Lab Digitizer",
                "identifier": "D1:CH0@192.0.2.10:30431",
            },
            "n42_detector": {"name": "D1:CH0", "category": "Other", "kind": "Other"},
        },
        energy_kev=channels * 2.0,
    )


def test_load_multi_spectrum_n42_with_counted_zeroes(tmp_path: Path) -> None:
    path = tmp_path / "multi.n42"
    path.write_text(_document(), encoding="utf-8")

    spectra = load_spectra(path)

    assert len(spectra) == 2
    assert spectra[0].source == "n42"
    assert spectra[0].counts.tolist() == [0.0, 0.0, 5.0, 0.0]
    # CoefficientValues 0 2 0 put channel k at 2k..2k+2 keV (N42.42 channel
    # positions start at 0.0), so its centre is 2k + 1 keV.
    assert spectra[0].energy_kev.tolist() == [1.0, 3.0, 5.0, 7.0]
    assert spectra[0].metadata["elapsed_s"] == pytest.approx(10.0)
    assert spectra[0].metadata["live_time_s"] == pytest.approx(9.5)
    assert spectra[0].metadata["n42_detector"] == {
        "id": "Detector-1",
        "name": "Gamma input",
        "category": "Gamma",
        "kind": "NaI",
        "description": "",
    }
    assert "Spectrum-2" in spectra[1].label


def test_validation_rejects_entities_and_boundary_mismatch(tmp_path: Path) -> None:
    entity_path = tmp_path / "entity.n42"
    entity_path.write_text(
        '<!DOCTYPE x [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        f'<RadInstrumentData xmlns="{N42}"/>',
        encoding="utf-8",
    )
    with pytest.raises(N42ValidationError, match="entities are not allowed"):
        validate_n42(entity_path)

    mismatch_path = tmp_path / "mismatch.n42"
    mismatch_path.write_text(_document(boundaries="0 1 2 3"), encoding="utf-8")
    with pytest.raises(N42ValidationError, match="EnergyBoundaryValues has 4 entries"):
        validate_n42(mismatch_path)


def test_n42_spectrum_export_round_trip_and_no_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "spectrum.n42"
    source = _spectrum()

    export_n42_spectrum(path, source)
    validate_n42(path)
    loaded = load_n42_spectra(path)

    assert len(loaded) == 1
    assert np.allclose(loaded[0].counts, source.counts)
    assert np.allclose(loaded[0].energy_kev, source.energy_kev)
    assert loaded[0].metadata["live_time_s"] == pytest.approx(9.5)
    root = ET.parse(path).getroot()
    instrument = root.find(f"{{{N42}}}RadInstrumentInformation")
    detector = root.find(f"{{{N42}}}RadDetectorInformation")
    assert instrument is not None
    assert detector is not None
    assert instrument.findtext(f"{{{N42}}}RadInstrumentIdentifier") == (
        "D1:CH0@192.0.2.10:30431"
    )
    assert detector.findtext(f"{{{N42}}}RadDetectorCategoryCode") == "Other"

    with pytest.raises(FileExistsError):
        export_n42_spectrum(path, source)


def test_n42_export_rebases_calibration_to_exported_channel_indices(tmp_path: Path) -> None:
    coordinates = np.arange(10.0, 20.0)
    spectrum = Spectrum.create(
        label="cropped calibrated spectrum",
        x=coordinates,
        counts=np.arange(1.0, 11.0),
        source="derived",
        metadata={
            "elapsed_s": 10.0,
            "live_time_s": 9.5,
            "created_utc": "2026-10-14T09:59:50+00:00",
            "energy_calibration_coefficients_kev": [0.0, 2.0],
        },
        energy_kev=coordinates * 2.0,
        poisson_counts=False,
    )
    path = tmp_path / "cropped.n42"

    export_n42_spectrum(path, spectrum)
    imported = load_n42_spectra(path)[0]

    assert imported.x.tolist() == list(np.arange(10, dtype=np.float64))
    assert np.allclose(imported.energy_kev, spectrum.energy_kev)


@pytest.mark.parametrize(
    ("metadata_update", "message"),
    [
        ({"calibration_stale": True}, "stale energy calibration"),
        ({"energy_calibration_coefficients_kev": None}, "applied energy calibration"),
        ({"live_time_s": None}, "elapsed_s and live_time_s"),
    ],
)
def test_n42_export_rejects_unreliable_measurement_metadata(
    tmp_path: Path,
    metadata_update: dict[str, object],
    message: str,
) -> None:
    original = _spectrum()
    metadata = {**original.metadata, **metadata_update}
    energy = (
        None
        if metadata_update.get("energy_calibration_coefficients_kev") is None
        else original.energy_kev
    )
    spectrum = Spectrum.create(
        label=original.label,
        x=original.x,
        counts=original.counts,
        source="mca",
        metadata=metadata,
        energy_kev=energy,
    )
    with pytest.raises(ValueError, match=message):
        export_n42_spectrum(tmp_path / "bad.n42", spectrum)


def test_peak_fit_export_contains_n42_peak_results(tmp_path: Path) -> None:
    spectrum = _spectrum()
    spec = PeakFitSpec(
        peak_count=1,
        background="linear",
        fit_min=30.0,
        fit_max=90.0,
        peak_centers=(60.0,),
    )
    result = fit_spectrum_peaks(spectrum, spec)
    path = tmp_path / "fit.n42"

    export_n42_peak_fit(path, spectrum=spectrum, spec=spec, result=result)
    validate_n42(path)

    root = ET.parse(path).getroot()
    peak = root.find(f".//{{{N42}}}SpectrumPeak")
    assert peak is not None
    assert float(peak.findtext(f"{{{N42}}}SpectrumPeakEnergyValue", "0")) == pytest.approx(120)
    assert float(peak.findtext(f"{{{N42}}}SpectrumPeakFWHMValue", "0")) > 0
    assert float(peak.findtext(f"{{{N42}}}SpectrumPeakNetAreaValue", "0")) > 0


def test_n42_export_marks_kevee_calibration_with_a_schema_valid_remark(tmp_path: Path) -> None:
    source = _spectrum()
    kevee = Spectrum.create(
        label=source.label,
        x=source.x,
        counts=source.counts,
        source="mca",
        metadata={**source.metadata, "energy_unit": "keVee"},
        energy_kev=source.energy_kev,
    )
    assert kevee.energy_unit == "keVee"
    path = tmp_path / "kevee.n42"

    export_n42_spectrum(path, kevee)
    validate_n42(path)

    calibration = ET.parse(path).getroot().find(f"{{{N42}}}EnergyCalibration")
    assert calibration is not None
    remark = calibration.findtext(f"{{{N42}}}Remark")
    assert remark is not None and "keVee" in remark
    plain = tmp_path / "kev.n42"
    export_n42_spectrum(plain, source)
    calibration = ET.parse(plain).getroot().find(f"{{{N42}}}EnergyCalibration")
    assert calibration is not None
    remarks = [element.text or "" for element in calibration.findall(f"{{{N42}}}Remark")]
    assert not any("keVee" in remark for remark in remarks)


# ---------------------------------------------------------------------------
# Count units, keVee, channel convention, rebin, and energy corrections.

_NLAB_CREATOR = "Nuclear Lab Digitizer Community Edition"


def _calibrated(
    coefficients: list[float],
    channels: int,
    *,
    metadata: dict[str, object] | None = None,
) -> Spectrum:
    x = np.arange(channels, dtype=np.float64)
    return Spectrum.create(
        label="calibrated",
        x=x,
        counts=np.arange(1.0, channels + 1.0),
        source="mca",
        metadata={
            "elapsed_s": 10.0,
            "live_time_s": 10.0,
            "created_utc": "2026-10-14T09:59:50+00:00",
            "energy_calibration_coefficients_kev": coefficients,
            **(metadata or {}),
        },
        energy_kev=np.polynomial.polynomial.polyval(x, coefficients),
    )


def _single_spectrum_document(
    calibration: str,
    channel_data: str,
    *,
    creator: str = "Third-party writer",
    software_version: str = "1.0",
) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<RadInstrumentData xmlns="{N42}" n42DocUUID="12345678-1234-1234-1234-123456789abc">
  <RadInstrumentDataCreatorName>{creator}</RadInstrumentDataCreatorName>
  <RadInstrumentInformation id="Instrument-1">
    <RadInstrumentManufacturerName>Example</RadInstrumentManufacturerName>
    <RadInstrumentIdentifier>ABC</RadInstrumentIdentifier>
    <RadInstrumentModelName>Model</RadInstrumentModelName>
    <RadInstrumentClassCode>Other</RadInstrumentClassCode>
    <RadInstrumentVersion>
      <RadInstrumentComponentName>Software</RadInstrumentComponentName>
      <RadInstrumentComponentVersion>{software_version}</RadInstrumentComponentVersion>
    </RadInstrumentVersion>
  </RadInstrumentInformation>
  <RadDetectorInformation id="Detector-1">
    <RadDetectorName>Gamma input</RadDetectorName>
    <RadDetectorCategoryCode>Gamma</RadDetectorCategoryCode>
    <RadDetectorKindCode>NaI</RadDetectorKindCode>
  </RadDetectorInformation>
  <EnergyCalibration id="EnergyCalibration-1">{calibration}</EnergyCalibration>
  <RadMeasurement id="Measurement-1">
    <MeasurementClassCode>Foreground</MeasurementClassCode>
    <StartDateTime>2026-10-14T09:59:50Z</StartDateTime>
    <RealTimeDuration>PT10S</RealTimeDuration>
    <Spectrum id="Spectrum-1" energyCalibrationReference="EnergyCalibration-1"
        radDetectorInformationReference="Detector-1">
      <LiveTimeDuration>PT10S</LiveTimeDuration>
      <ChannelData>{channel_data}</ChannelData>
    </Spectrum>
  </RadMeasurement>
</RadInstrumentData>
"""


def _load_document(tmp_path: Path, name: str, text: str) -> Spectrum:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    spectra = load_n42_spectra(path)
    assert len(spectra) == 1
    return spectra[0]


@pytest.mark.parametrize(
    ("mode", "unit"),
    [("elapsed", "counts/s"), ("area", "fraction"), ("maximum", "fraction")],
)
def test_n42_export_refuses_normalized_values_in_the_counts_field(
    tmp_path: Path,
    mode: NormalizationMode,
    unit: str,
) -> None:
    raw = _spectrum()
    normalized = normalize_spectrum(raw, mode)
    assert raw.counts_unit == "counts"
    assert normalized.counts_unit != "counts"

    with pytest.raises(ValueError, match=unit):
        export_n42_spectrum(tmp_path / "normalized.n42", normalized)
    spec = PeakFitSpec(
        peak_count=1, background="linear", fit_min=30.0, fit_max=90.0, peak_centers=(60.0,)
    )
    result = fit_spectrum_peaks(raw, spec)
    with pytest.raises(ValueError, match=unit):
        export_n42_peak_fit(tmp_path / "fit.n42", spectrum=normalized, spec=spec, result=result)
    # A later operation keeps the unit, and so does a native CSV round trip.
    with pytest.raises(ValueError, match=unit):
        export_n42_spectrum(tmp_path / "scaled.n42", scale_spectrum(normalized, 2.0))
    csv_path = tmp_path / "normalized.csv"
    export_spectrum_csv(csv_path, normalized)
    with pytest.raises(ValueError, match=unit):
        export_n42_spectrum(tmp_path / "from_csv.n42", load_csv_spectrum(csv_path))
    assert not (tmp_path / "normalized.n42").exists()
    # Raw counts still export.
    export_n42_spectrum(tmp_path / "raw.n42", raw)


def test_cps_csv_column_is_not_exported_as_n42_counts(tmp_path: Path) -> None:
    path = tmp_path / "rates.csv"
    path.write_text("channel,energy_kev,cps\n0,10,1.5\n1,12,2.5\n2,14,0.5\n", encoding="utf-8")
    loaded = load_csv_spectrum(path)
    assert loaded.counts_unit == "counts/s"
    with pytest.raises(ValueError, match="counts/s"):
        export_n42_spectrum(tmp_path / "rates.n42", loaded)


def test_n42_import_restores_kevee_from_its_calibration_remark(tmp_path: Path) -> None:
    source = _calibrated([0.0, 2.0], 64, metadata={"energy_unit": "keVee"})
    path = tmp_path / "kevee.n42"

    export_n42_spectrum(path, source)
    imported = load_n42_spectra(path)[0]

    assert imported.energy_unit == "keVee"
    np.testing.assert_allclose(imported.counts, source.counts)
    assert imported.energy_kev is not None and source.energy_kev is not None
    np.testing.assert_allclose(imported.energy_kev, source.energy_kev, rtol=0, atol=1e-9)
    plain = tmp_path / "kev.n42"
    export_n42_spectrum(plain, _calibrated([0.0, 2.0], 64))
    assert load_n42_spectra(plain)[0].energy_unit == "keV"


def test_n42_peak_fit_export_labels_kevee_peak_values(tmp_path: Path) -> None:
    channels = np.arange(128, dtype=np.float64)
    counts = 4.0 + 100.0 * np.exp(-0.5 * np.square((channels - 60.0) / 4.0))
    spectrum = Spectrum.create(
        label="kevee",
        x=channels,
        counts=counts,
        source="mca",
        metadata={
            "elapsed_s": 10.0,
            "live_time_s": 9.5,
            "created_utc": "2026-10-14T09:59:50+00:00",
            "energy_unit": "keVee",
        },
        energy_kev=channels * 2.0 + 1.0,
    )
    spec = PeakFitSpec(
        peak_count=1, background="linear", fit_min=30.0, fit_max=90.0, peak_centers=(60.0,)
    )
    result = fit_spectrum_peaks(spectrum, spec)
    path = tmp_path / "fit.n42"

    export_n42_peak_fit(path, spectrum=spectrum, spec=spec, result=result)
    validate_n42(path)

    root = ET.parse(path).getroot()
    energy = root.find(f".//{{{N42}}}SpectrumPeakEnergyValue")
    fwhm = root.find(f".//{{{N42}}}SpectrumPeakFWHMValue")
    assert energy is not None and energy.get("units") == "keVee"
    assert fwhm is not None and fwhm.get("units") == "keVee"
    peaks = root.find(f".//{{{N42}}}SpectrumPeakAnalysisResults")
    assert peaks is not None
    remark = peaks.findtext(f"{{{N42}}}Remark")
    assert remark is not None and "keVee" in remark


def test_n42_rebin_with_incomplete_last_group_keeps_bin_centres(tmp_path: Path) -> None:
    rebinned = rebin_spectrum(_calibrated([10.0, 2.0], 5), 2)
    assert rebinned.energy_kev is not None
    assert rebinned.energy_kev.tolist() == [11.0, 15.0, 18.0]
    path = tmp_path / "rebinned.n42"

    export_n42_spectrum(path, rebinned)
    imported = load_n42_spectra(path)[0]

    np.testing.assert_allclose(imported.counts, rebinned.counts)
    assert imported.energy_kev is not None
    np.testing.assert_allclose(imported.energy_kev, [11.0, 15.0, 18.0], rtol=0, atol=1e-9)


@pytest.mark.parametrize("channels", [64, 63])
def test_n42_rebin_with_quadratic_calibration_keeps_bin_centres(
    tmp_path: Path,
    channels: int,
) -> None:
    rebinned = rebin_spectrum(_calibrated([3.0, 2.5, 0.01], channels), 4)
    assert rebinned.energy_kev is not None
    path = tmp_path / "rebinned.n42"

    export_n42_spectrum(path, rebinned)
    imported = load_n42_spectra(path)[0]

    np.testing.assert_allclose(imported.counts, rebinned.counts)
    assert imported.energy_kev is not None
    np.testing.assert_allclose(imported.energy_kev, rebinned.energy_kev, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "coefficients",
    [[0.0, 2.0], [3.0, 2.5, 0.01], [-21.8, 12.1, 6.55e-3]],
)
def test_n42_raw_spectrum_round_trip_keeps_centres_exactly(
    tmp_path: Path,
    coefficients: list[float],
) -> None:
    source = _calibrated(coefficients, 256)
    path = tmp_path / "raw.n42"

    export_n42_spectrum(path, source)
    imported = load_n42_spectra(path)[0]

    assert imported.energy_kev is not None and source.energy_kev is not None
    np.testing.assert_allclose(imported.energy_kev, source.energy_kev, rtol=0, atol=1e-9)


def test_n42_coefficient_and_boundary_calibrations_give_the_same_axis(tmp_path: Path) -> None:
    coefficients = [5.0, 12.1, 6.55e-3]
    channels = 256
    edges = np.polynomial.polynomial.polyval(np.arange(channels + 1.0), coefficients)
    channel_data = " ".join(str(value) for value in range(1, channels + 1))
    by_coefficients = _load_document(
        tmp_path,
        "coefficients.n42",
        _single_spectrum_document(
            "<CoefficientValues>5 12.1 6.55e-3</CoefficientValues>", channel_data
        ),
    )
    by_boundaries = _load_document(
        tmp_path,
        "boundaries.n42",
        _single_spectrum_document(
            "<EnergyBoundaryValues>"
            + " ".join(format(value, ".17g") for value in edges)
            + "</EnergyBoundaryValues>",
            channel_data,
        ),
    )

    # N42.42: channel position C starts at 0.0 for the first channel and the
    # boundary list holds each channel's start energy, so channel k spans
    # E(k)..E(k+1) in both representations.
    expected = (edges[:-1] + edges[1:]) / 2.0
    assert by_coefficients.energy_kev is not None and by_boundaries.energy_kev is not None
    np.testing.assert_allclose(by_coefficients.energy_kev, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(by_boundaries.energy_kev, expected, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(by_coefficients.counts, by_boundaries.counts)


# Calibration elements exactly as the nlab 0.7.2-0.9.9 N42 writer produced
# them for a [3, 2.5, 0.01] quadratic (8 channels) and for
# rebin_spectrum(<5 channels, 10 + 2 x keV>, 2), whose centres are 11, 15 and
# 18 keV.  That writer evaluated CoefficientValues at the integer channel
# index for the bin centre and wrote midpoints between centres as boundaries.
_LEGACY_QUADRATIC = "<CoefficientValues>3 2.5 0.01</CoefficientValues>"
_LEGACY_REBIN = "<EnergyBoundaryValues>9 13 16.5 19.5</EnergyBoundaryValues>"


@pytest.mark.parametrize("version", ["0.7.2", "0.9.9"])
def test_n42_reads_legacy_nlab_exports_as_they_were_written(
    tmp_path: Path,
    version: str,
) -> None:
    quadratic = _load_document(
        tmp_path,
        "quadratic.n42",
        _single_spectrum_document(
            _LEGACY_QUADRATIC,
            "1 2 3 4 5 6 7 8",
            creator=_NLAB_CREATOR,
            software_version=version,
        ),
    )
    rebinned = _load_document(
        tmp_path,
        "rebinned.n42",
        _single_spectrum_document(
            _LEGACY_REBIN,
            "3 7 5",
            creator=_NLAB_CREATOR,
            software_version=version,
        ),
    )

    assert quadratic.energy_kev is not None and rebinned.energy_kev is not None
    np.testing.assert_allclose(
        quadratic.energy_kev,
        np.polynomial.polynomial.polyval(np.arange(8.0), [3.0, 2.5, 0.01]),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(rebinned.energy_kev, [11.0, 15.0, 18.0], rtol=0, atol=1e-12)
    # The same values from another writer follow the N42.42 convention.
    third_party = _load_document(
        tmp_path,
        "third_party.n42",
        _single_spectrum_document(_LEGACY_QUADRATIC, "1 2 3 4 5 6 7 8"),
    )
    edges = np.polynomial.polynomial.polyval(np.arange(9.0), [3.0, 2.5, 0.01])
    assert third_party.energy_kev is not None
    np.testing.assert_allclose(
        third_party.energy_kev, (edges[:-1] + edges[1:]) / 2.0, rtol=0, atol=1e-12
    )


def test_n42_export_marks_its_channel_convention_and_reexports_exactly(tmp_path: Path) -> None:
    source = _calibrated([3.0, 2.5, 0.01], 32)
    assert source.energy_kev is not None
    first = tmp_path / "first.n42"
    export_n42_spectrum(first, source)
    imported = load_n42_spectra(first)[0]
    second = tmp_path / "second.n42"

    export_n42_spectrum(second, imported)
    reimported = load_n42_spectra(second)[0]

    assert reimported.energy_kev is not None
    np.testing.assert_allclose(reimported.energy_kev, source.energy_kev, rtol=0, atol=1e-9)
    calibration = ET.parse(first).getroot().find(f"{{{N42}}}EnergyCalibration")
    assert calibration is not None
    values = np.asarray(
        calibration.findtext(f"{{{N42}}}CoefficientValues", "").split(), dtype=np.float64
    )
    # Another N42.42 reader sees channel k span E(k)..E(k+1).
    edges = np.polynomial.polynomial.polyval(np.arange(33.0), values)
    np.testing.assert_allclose((edges[:-1] + edges[1:]) / 2.0, source.energy_kev, atol=1e-9)


_DEVIATION = (
    "<CoefficientValues>0 2 0</CoefficientValues>"
    "<EnergyValues>0 100 1000</EnergyValues>"
    "<EnergyDeviationValues>{deviation}</EnergyDeviationValues>"
)


def test_n42_energy_corrections_keep_the_channel_axis_with_a_reason(tmp_path: Path) -> None:
    corrected = _load_document(
        tmp_path,
        "corrected.n42",
        _single_spectrum_document(_DEVIATION.format(deviation="5 5 5"), "1 2 3 4"),
    )

    assert corrected.energy_kev is None
    assert corrected.axis_unit == "channel"
    np.testing.assert_array_equal(corrected.counts, [1, 2, 3, 4])
    warnings = corrected.metadata["import_warnings"]
    assert isinstance(warnings, list) and len(warnings) == 1
    assert "EnergyDeviationValues" in warnings[0] and "channel axis" in warnings[0]
    with pytest.raises(ValueError, match="energy calibration"):
        export_n42_spectrum(tmp_path / "reexport.n42", corrected)

    zero = _load_document(
        tmp_path,
        "zero.n42",
        _single_spectrum_document(_DEVIATION.format(deviation="0 0 0"), "1 2 3 4"),
    )
    assert zero.energy_kev is not None
    assert "import_warnings" not in zero.metadata
