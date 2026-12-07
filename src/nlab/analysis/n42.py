"""Secure ANSI/IEEE N42.42 spectrum validation, import, and export.

The bundled schema files are the NIST-published ANSI/IEEE N42.42-2020
artifacts.  The standard intentionally retains the 2011 XML namespace.
External entities, schemas, and location hints are never resolved.

The format is defined by ANSI/IEEE N42.42-2020; NIST publishes its schemas.

Channel convention.  The schema annotations define the channel position
``C`` of ``CoefficientValues`` with "the first channel starts at 0.0"
(``EnergyDeviationValues``) and ``EnergyBoundaryValues`` as "the energy of the
start of each channel ... and the end of the last channel".  Channel ``k``
therefore spans ``E(k)`` to ``E(k + 1)`` in both representations, and this
module takes a channel's energy as the midpoint of those two energies, so a
coefficient calibration and the boundary list it implies give the same axis.
NIST's Annex B example (CoefficientValues -21.8 12.1 6.55e-3) and its
alternate-energy-calibration variant agree with this to the 0.001 keV
rounding of the boundary file, except for the first two boundaries, which
that file raises from -21.8 and -9.7 keV to non-negative values.

nlab 0.7.2-0.9.9 wrote coefficients that give the bin centre at the integer
channel index, and boundaries halfway between neighbouring centres, without
saying so.  Their documents carry this module's creator name and lack the
channel-convention remark that later exports add, which is how the reader
recognises and decodes them as they were written.

References
----------
ANSI/IEEE N42.42-2020. American National Standard Data Format for
    Radiation Detectors Used for Homeland Security. IEEE, 2020. Schemas:
    https://www.nist.gov/pml/radiation-physics/ansiieee-n4242-2020-version
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from importlib import resources
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4
from xml.etree import ElementTree as ET

import numpy as np

from nlab import _version
from nlab.analysis.spectrum import Spectrum

if TYPE_CHECKING:
    # xmlschema (~0.18 s) is imported at runtime only when an N42 document
    # is validated, not at application start.
    import xmlschema

    from nlab.analysis.peak_fitting import PeakFitResult, PeakFitSpec

N42_NAMESPACE = "http://physics.nist.gov/N42/2011/N42"
_Q = f"{{{N42_NAMESPACE}}}"
_MAX_XML_BYTES = 64 * 1024 * 1024
_MAX_CHANNELS = 10_000_000
_CREATOR_NAME = "Nuclear Lab Digitizer Community Edition"
_KEVEE_REMARK = (
    "Energy values are electron-equivalent light output (keVee) from a "
    "Compton-edge calibration, not deposited photon energy in keV."
)
_CHANNEL_CONVENTION_REMARK = (
    "Channel positions follow ANSI/IEEE N42.42: the first channel starts at "
    "position 0.0, channel k spans positions k to k+1, and a channel's energy is "
    "the midpoint of its start and end energies."
)
_STANDARD_CONVENTION = "ANSI/IEEE N42.42 channel start"
_LEGACY_CONVENTION = "nlab 0.9.9 and earlier: channel centre"
# Agreement, relative to the largest energy, required before an exported
# calibration is accepted as reproducing the spectrum's bin-centre energies:
# a few hundred float64 rounding steps, far below any physical resolution.
_CENTRE_TOLERANCE = 1e-12
_DURATION_RE = re.compile(
    r"P(?:(?P<days>\d+(?:\.\d+)?)D)?(?:T(?:(?P<hours>\d+(?:\.\d+)?)H)?"
    r"(?:(?P<minutes>\d+(?:\.\d+)?)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?"
)

ET.register_namespace("", N42_NAMESPACE)


class N42ValidationError(ValueError):
    """Raised when an N42 document fails safe parsing or conformance checks."""


@dataclass(frozen=True)
class N42ExportMetadata:
    """Instrument and detector identity written into an exported N42 document."""

    instrument_manufacturer: str = "Eastern Wall Technologies"
    instrument_model: str = "Nuclear Lab Digitizer"
    instrument_identifier: str = "Nuclear Lab Digitizer"
    instrument_description: str = "Nuclear Lab Digitizer MCA"
    instrument_class: str = "Other"
    detector_name: str = "MCA detector input"
    detector_category: str = "Other"
    detector_kind: str = "Other"
    detector_description: str = "Detector material and geometry not specified"
    measurement_class: str = "NotSpecified"


def validate_n42(path: Path) -> None:
    """Validate a local N42 document without resolving external resources."""
    _validated_root(_read_limited(Path(path)))


def load_n42_spectra(path: Path) -> list[Spectrum]:
    """Validate and load every Spectrum in an N42 RadInstrumentData document."""
    path = Path(path)
    root = _validated_root(_read_limited(path))
    calibrations = {
        element.attrib["id"]: element
        for element in root.iter(_Q + "EnergyCalibration")
        if "id" in element.attrib
    }
    detectors = {
        element.attrib["id"]: _detector_metadata(element)
        for element in root.iter(_Q + "RadDetectorInformation")
        if "id" in element.attrib
    }
    instrument = root.find(_Q + "RadInstrumentInformation")
    instrument_metadata = _instrument_metadata(instrument)
    contexts: dict[int, ET.Element] = {}
    for container_name in ("RadMeasurement", "DerivedData"):
        for container in root.iter(_Q + container_name):
            for spectrum_element in container.findall(_Q + "Spectrum"):
                contexts[id(spectrum_element)] = container

    spectra: list[Spectrum] = []
    for index, element in enumerate(root.iter(_Q + "Spectrum"), start=1):
        context = contexts.get(id(element))
        if context is None:
            raise N42ValidationError("N42 Spectrum is outside RadMeasurement or DerivedData")
        calibration_id = element.get("energyCalibrationReference", "")
        calibration = calibrations.get(calibration_id)
        if calibration is None:
            raise N42ValidationError(
                f"N42 Spectrum {element.get('id', index)!r} references missing "
                f"EnergyCalibration {calibration_id!r}"
            )
        channel_data = element.find(_Q + "ChannelData")
        assert channel_data is not None  # Required by the validated schema.
        counts = _decode_channel_data(channel_data)
        channels = np.arange(len(counts), dtype=np.float64)
        axis = _calibration_axis(
            calibration,
            len(counts),
            legacy_nlab=_legacy_nlab_calibration(root, calibration),
        )

        elapsed_s = _duration_child(context, "RealTimeDuration")
        live_time_s = _duration_child(element, "LiveTimeDuration")
        detector_id = element.get("radDetectorInformationReference")
        detector = detectors.get(detector_id or "", {})
        measurement_id = context.get("id", "")
        spectrum_id = element.get("id", f"Spectrum-{index}")
        measurement_class = _child_text(context, "MeasurementClassCode")
        label_parts = [path.stem, measurement_class, str(detector.get("name", "")), spectrum_id]
        label = " — ".join(part for part in label_parts if part)
        metadata: dict[str, object] = {
            "path": str(path),
            "format": "ANSI/IEEE N42.42",
            "n42_document_uuid": root.get("n42DocUUID", ""),
            "n42_document_datetime": root.get("n42DocDateTime", ""),
            "n42_measurement_id": measurement_id,
            "n42_spectrum_id": spectrum_id,
            "n42_measurement_class": measurement_class,
            "n42_start_datetime": _child_text(context, "StartDateTime"),
            "n42_energy_calibration_id": calibration_id,
            "n42_detector_id": detector_id or "",
            "n42_instrument": instrument_metadata,
            "n42_detector": detector,
            "elapsed_s": elapsed_s,
            "live_time_s": live_time_s,
            **axis.metadata,
        }
        if axis.warnings:
            metadata["import_warnings"] = list(axis.warnings)
        spectra.append(
            Spectrum.create(
                label=label,
                x=channels,
                counts=counts,
                axis_unit="channel",
                source="n42",
                metadata=metadata,
                energy_kev=axis.energy,
                poisson_counts=bool(
                    np.all(counts >= 0)
                    and np.allclose(counts, np.rint(counts), rtol=0, atol=1e-12)
                ),
            )
        )
    if not spectra:
        raise ValueError("N42 document contains no spectra")
    return spectra


def export_n42_spectrum(
    path: Path,
    spectrum: Spectrum,
    *,
    export_metadata: N42ExportMetadata | None = None,
) -> None:
    """Export one calibrated, timed spectrum as a conformant N42 document."""
    root, _measurement_id = _build_document(spectrum, export_metadata=export_metadata)
    _write_validated(Path(path), root)


def export_n42_peak_fit(
    path: Path,
    *,
    spectrum: Spectrum,
    spec: PeakFitSpec,
    result: PeakFitResult,
    export_metadata: N42ExportMetadata | None = None,
) -> None:
    """Export a spectrum and its fitted peak results in one N42 document."""
    root, measurement_id = _build_document(spectrum, export_metadata=export_metadata)
    analysis = ET.SubElement(
        root,
        _Q + "AnalysisResults",
        {"id": "AnalysisResults-1", "radMeasurementReferences": measurement_id},
    )
    _sub(analysis, "AnalysisStartDateTime", _utc_now())
    _sub(analysis, "AnalysisAlgorithmName", "NLab MCA constrained peak fit")
    _sub(analysis, "AnalysisAlgorithmCreatorName", "Eastern Wall Technologies")
    _sub(analysis, "AnalysisAlgorithmDescription", _fit_description(spec, result))
    version = ET.SubElement(analysis, _Q + "AnalysisAlgorithmVersion")
    _sub(version, "AnalysisAlgorithmComponentName", "nlab")
    _sub(version, "AnalysisAlgorithmComponentVersion", _version.__version__)
    _sub(analysis, "AnalysisResultStatusCode", "Success" if result.success else "Failure")
    peaks_element = ET.SubElement(analysis, _Q + "SpectrumPeakAnalysisResults")
    unit = spectrum.energy_unit
    if unit == "keVee":
        # The schema documents keV for these fields; say plainly that they
        # hold light output and label each value with its real unit.
        _sub(
            peaks_element,
            "Remark",
            "Peak energy and FWHM values are electron-equivalent light output (keVee) "
            "on a Compton-edge calibration, not photon energy in keV.",
        )
    for peak in result.peaks:
        energy_kev = peak.energy_kev
        if energy_kev is None:
            energy_kev = spectrum.energy(peak.center)
        if energy_kev is None or not math.isfinite(energy_kev) or energy_kev <= 0:
            raise ValueError("N42 peak export requires positive calibrated peak energies")
        peak_element = ET.SubElement(peaks_element, _Q + "SpectrumPeak")
        _sub(peak_element, "SpectrumPeakEnergyValue", _number(energy_kev), units=unit)
        fwhm_kev = peak.energy_fwhm_kev
        if fwhm_kev is None:
            fwhm_kev = _energy_width(spectrum, peak.center, peak.fwhm)
        if fwhm_kev is not None and math.isfinite(fwhm_kev) and fwhm_kev > 0:
            _sub(peak_element, "SpectrumPeakFWHMValue", _number(fwhm_kev), units=unit)
        if math.isfinite(peak.area) and peak.area >= 0:
            _sub(peak_element, "SpectrumPeakNetAreaValue", _number(peak.area))
        if (
            peak.area_stderr is not None
            and math.isfinite(peak.area_stderr)
            and peak.area_stderr >= 0
        ):
            _sub(
                peak_element,
                "SpectrumPeakNetAreaUncertaintyValue",
                _number(peak.area_stderr),
            )
    _write_validated(Path(path), root)


def n42_export_metadata_from_spectrum(spectrum: Spectrum) -> N42ExportMetadata:
    """Build export identity from explicit spectrum metadata, using honest defaults."""
    raw_instrument = spectrum.metadata.get("n42_instrument", {})
    raw_detector = spectrum.metadata.get("n42_detector", {})
    instrument = raw_instrument if isinstance(raw_instrument, Mapping) else {}
    detector = raw_detector if isinstance(raw_detector, Mapping) else {}
    measurement_class = spectrum.metadata.get("n42_measurement_class", "NotSpecified")
    return N42ExportMetadata(
        instrument_manufacturer=_mapping_text(
            instrument,
            "manufacturer",
            "Eastern Wall Technologies",
        ),
        instrument_model=_mapping_text(instrument, "model", "Nuclear Lab Digitizer"),
        instrument_identifier=_mapping_text(
            instrument,
            "identifier",
            "Nuclear Lab Digitizer",
        ),
        instrument_description=_mapping_text(
            instrument,
            "description",
            "Nuclear Lab Digitizer MCA",
        ),
        instrument_class=_mapping_text(instrument, "class", "Other"),
        detector_name=_mapping_text(detector, "name", "MCA detector input"),
        detector_category=_mapping_text(detector, "category", "Other"),
        detector_kind=_mapping_text(detector, "kind", "Other"),
        detector_description=_mapping_text(
            detector,
            "description",
            "Detector material and geometry not specified",
        ),
        measurement_class=(
            str(measurement_class)
            if str(measurement_class)
            in {"Foreground", "Background", "Calibration", "IntrinsicActivity", "NotSpecified"}
            else "NotSpecified"
        ),
    )


def _schema() -> xmlschema.XMLSchema10:
    return _cached_schema()


@lru_cache(maxsize=1)
def _cached_schema() -> xmlschema.XMLSchema10:
    import xmlschema

    data = resources.files("nlab.data")
    with resources.as_file(data) as data_path:
        base_uri = (data_path / "n42.xsd").resolve().as_uri()
        addin_uri = (data_path / "N42SchemaAddin-2020.xsd").resolve().as_uri()
        return xmlschema.XMLSchema10(
            [base_uri, addin_uri],
            allow="sandbox",
            defuse="always",
            use_location_hints=False,
            use_fallback=False,
            locations={N42_NAMESPACE: base_uri},
        )


def _validated_root(payload: bytes) -> ET.Element:
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise N42ValidationError("N42 XML declarations and entities are not allowed")
    import xmlschema

    try:
        resource = xmlschema.XMLResource(payload, allow="none", defuse="always")
    except (ET.ParseError, xmlschema.XMLResourceError) as exc:
        raise N42ValidationError(f"N42 XML is not safely parseable: {exc}") from exc
    errors = list(islice(_schema().iter_errors(resource, use_location_hints=False), 11))
    if errors:
        details = "; ".join(
            f"{error.path or '/'}: {error.reason}" for error in errors[:10]
        )
        if len(errors) > 10:
            details += "; additional errors omitted"
        raise N42ValidationError(f"N42 schema validation failed: {details}")
    root = resource.root
    if root.tag != _Q + "RadInstrumentData":
        raise N42ValidationError("N42 root element must be RadInstrumentData in the N42 namespace")
    _validate_supported_semantics(root)
    return root


def _validate_supported_semantics(root: ET.Element) -> None:
    calibrations = {
        element.get("id", ""): element for element in root.iter(_Q + "EnergyCalibration")
    }
    detectors = {
        element.get("id", "") for element in root.iter(_Q + "RadDetectorInformation")
    }
    for container_name in ("RadMeasurement", "DerivedData"):
        for container in root.iter(_Q + container_name):
            real_time_s = _duration_child(container, "RealTimeDuration")
            for spectrum in container.findall(_Q + "Spectrum"):
                live_time_s = _duration_child(spectrum, "LiveTimeDuration")
                if live_time_s > real_time_s * (1.0 + 1e-12):
                    raise N42ValidationError(
                        f"Spectrum {spectrum.get('id', '(unnamed)')!r} has live time "
                        "greater than its measurement real time"
                    )
    for element in root.iter(_Q + "Spectrum"):
        spectrum_id = element.get("id", "(unnamed)")
        calibration_id = element.get("energyCalibrationReference", "")
        calibration = calibrations.get(calibration_id)
        if calibration is None:
            raise N42ValidationError(
                f"Spectrum {spectrum_id!r} does not reference an EnergyCalibration"
            )
        detector_id = element.get("radDetectorInformationReference")
        if detector_id and detector_id not in detectors:
            raise N42ValidationError(
                f"Spectrum {spectrum_id!r} references a non-detector ID {detector_id!r}"
            )
        channel_data = element.find(_Q + "ChannelData")
        if channel_data is None:
            continue
        counts = _decode_channel_data(channel_data)
        boundaries = calibration.find(_Q + "EnergyBoundaryValues")
        if boundaries is not None:
            values = _double_list(boundaries.text, field="EnergyBoundaryValues")
            if len(values) != len(counts) + 1:
                raise N42ValidationError(
                    f"Spectrum {spectrum_id!r} has {len(counts)} channels but its "
                    f"EnergyBoundaryValues has {len(values)} entries"
                )
            if np.any(np.diff(values) <= 0):
                raise N42ValidationError("EnergyBoundaryValues must be strictly increasing")
        _calibration_axis(
            calibration,
            len(counts),
            legacy_nlab=_legacy_nlab_calibration(root, calibration),
        )


def _read_limited(path: Path) -> bytes:
    with path.open("rb") as source:
        payload = source.read(_MAX_XML_BYTES + 1)
    if len(payload) > _MAX_XML_BYTES:
        raise N42ValidationError(
            f"N42 XML exceeds the {_MAX_XML_BYTES // (1024 * 1024)} MiB safety limit"
        )
    return payload


def _decode_channel_data(element: ET.Element) -> np.ndarray:
    encoded = _double_list(element.text, field="ChannelData")
    compression = element.get("compressionCode", "None")
    if compression in {"", "None"}:
        if len(encoded) > _MAX_CHANNELS:
            raise N42ValidationError("N42 spectrum exceeds the channel-count safety limit")
        return encoded
    if compression != "CountedZeroes":
        raise N42ValidationError(f"unsupported N42 ChannelData compression {compression!r}")
    values: list[float] = []
    index = 0
    while index < len(encoded):
        value = float(encoded[index])
        if value != 0:
            values.append(value)
            index += 1
            continue
        if index + 1 >= len(encoded):
            raise N42ValidationError("CountedZeroes ChannelData ends with a zero marker")
        run_value = float(encoded[index + 1])
        run = int(run_value)
        if run_value != run or run <= 0:
            raise N42ValidationError("CountedZeroes run lengths must be positive integers")
        if len(values) + run > _MAX_CHANNELS:
            raise N42ValidationError("N42 spectrum exceeds the channel-count safety limit")
        values.extend([0.0] * run)
        index += 2
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class _CalibrationAxis:
    """Bin-centre energies decoded from one EnergyCalibration, or why there are none."""

    energy: np.ndarray | None
    metadata: dict[str, object]
    warnings: tuple[str, ...] = ()


def _legacy_nlab_calibration(root: ET.Element, calibration: ET.Element) -> bool:
    """Return whether nlab 0.9.9 or earlier wrote this calibration (channel-centre convention)."""
    return _child_text(root, "RadInstrumentDataCreatorName") == _CREATOR_NAME and not _has_remark(
        calibration, _CHANNEL_CONVENTION_REMARK
    )


def _calibration_axis(
    calibration: ET.Element,
    channel_count: int,
    *,
    legacy_nlab: bool,
) -> _CalibrationAxis:
    metadata: dict[str, object] = {
        "n42_channel_convention": _LEGACY_CONVENTION if legacy_nlab else _STANDARD_CONVENTION,
    }
    if _has_remark(calibration, _KEVEE_REMARK):
        metadata["energy_unit"] = "keVee"
    coefficients = calibration.find(_Q + "CoefficientValues")
    if coefficients is not None:
        values = _double_list(coefficients.text, field="CoefficientValues")
        metadata["n42_coefficient_values_kev"] = values.tolist()
        if legacy_nlab:
            centre_coefficients = values
            energy = np.asarray(
                np.polynomial.polynomial.polyval(np.arange(channel_count), values),
                dtype=np.float64,
            )
        else:
            centre_coefficients = _centre_coefficients(values)
            edges = np.asarray(
                np.polynomial.polynomial.polyval(np.arange(channel_count + 1), values),
                dtype=np.float64,
            )
            energy = (edges[:-1] + edges[1:]) / 2.0
        calibration_key = "energy_calibration_coefficients_kev"
        # Coefficients mapping this spectrum's channel index to its bin-centre energy.
        calibration_value = centre_coefficients.tolist()
    else:
        boundaries = calibration.find(_Q + "EnergyBoundaryValues")
        if boundaries is None:
            raise N42ValidationError("EnergyCalibration has no supported calibration values")
        edges = _double_list(boundaries.text, field="EnergyBoundaryValues")
        if len(edges) != channel_count + 1:
            raise N42ValidationError("EnergyBoundaryValues length does not match ChannelData")
        legacy_energy = _legacy_boundary_centres(edges) if legacy_nlab else None
        energy = legacy_energy if legacy_energy is not None else (edges[:-1] + edges[1:]) / 2.0
        calibration_key = "energy_calibration_boundaries_kev"
        calibration_value = edges.tolist()
    date = _child_text(calibration, "CalibrationDateTime")
    if date:
        metadata["energy_calibration_datetime"] = date

    correction = _energy_correction_warning(calibration, metadata)
    if correction is not None:
        # The uncorrected axis would be wrong by the deviation; keep channels
        # and the raw calibration values for provenance only.
        metadata[f"n42_uncorrected_{calibration_key}"] = calibration_value
        return _CalibrationAxis(energy=None, metadata=metadata, warnings=(correction,))
    if not np.all(np.isfinite(energy)) or (len(energy) > 1 and np.any(np.diff(energy) <= 0)):
        raise N42ValidationError("N42 energy calibration is not finite and strictly increasing")
    metadata[calibration_key] = calibration_value
    return _CalibrationAxis(energy=energy, metadata=metadata)


def _energy_correction_warning(
    calibration: ET.Element,
    metadata: dict[str, object],
) -> str | None:
    """Explain why non-zero EnergyDeviationValues keep the channel axis.

    The schema defines E = E_predicted + deviation, interpolated over
    EnergyValues; nlab does not apply that correction yet.
    """
    deviation_element = calibration.find(_Q + "EnergyDeviationValues")
    if deviation_element is None:
        return None
    deviations = _double_list(deviation_element.text, field="EnergyDeviationValues")
    energy_element = calibration.find(_Q + "EnergyValues")
    if energy_element is not None:
        metadata["n42_energy_values_kev"] = _double_list(
            energy_element.text, field="EnergyValues"
        ).tolist()
    metadata["n42_energy_deviation_values_kev"] = deviations.tolist()
    if not np.any(deviations):
        return None
    largest = float(np.max(np.abs(deviations)))
    return (
        f"N42 EnergyCalibration {calibration.get('id', '')!r} has non-zero "
        f"EnergyDeviationValues (energy corrections up to {largest:g} keV). nlab does not "
        "apply N42 energy corrections yet, so the spectrum keeps its channel axis instead "
        "of showing uncorrected energies."
    )


def _centre_coefficients(values: np.ndarray) -> np.ndarray:
    """Map N42 channel-start coefficients to coefficients of channel-index bin centres.

    The midpoint of p(k) and p(k + 1) for p = p0 + p1 C + p2 C^2 is
    (p0 + p1/2 + p2/2) + (p1 + p2) k + p2 k^2.
    """
    p0, p1, p2 = np.pad(values, (0, max(0, 3 - len(values))))[:3]
    return np.asarray((p0 + p1 / 2.0 + p2 / 2.0, p1 + p2, p2), dtype=np.float64)


def _channel_start_coefficients(centre: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_centre_coefficients`."""
    q0, q1, q2 = np.pad(centre, (0, max(0, 3 - len(centre))))[:3]
    return np.asarray((q0 - q1 / 2.0, q1 - q2, q2), dtype=np.float64)


def _legacy_boundary_centres(edges: np.ndarray) -> np.ndarray | None:
    """Recover the centres nlab 0.9.9 and earlier wrote as midpoint boundaries.

    That writer stored b[0] = 2 c[0] - b[1], b[i] = (c[i-1] + c[i]) / 2 and
    b[n] = 2 c[n-1] - b[n-1], so c[0] = (b[0] + b[1]) / 2 and
    c[i] = 2 b[i] - c[i-1].  The last centre must also be the midpoint of the
    last two boundaries; otherwise the boundaries came from elsewhere (an
    imported file passed through unchanged) and ``None`` selects midpoints.
    """
    count = len(edges) - 1
    if count < 2:
        return None
    signs = np.where(np.arange(count) % 2 == 0, 1.0, -1.0)
    first = (edges[0] + edges[1]) / 2.0
    alternating = np.concatenate(([0.0], np.cumsum(2.0 * signs[1:] * edges[1:count])))
    centres = signs * (first + alternating)
    tolerance = _CENTRE_TOLERANCE * max(1.0, float(np.max(np.abs(edges))))
    if (
        not np.all(np.isfinite(centres))
        or abs(float(centres[-1]) - float(edges[-2] + edges[-1]) / 2.0) > tolerance
        or np.any(centres <= edges[:-1])
        or np.any(centres >= edges[1:])
    ):
        return None
    return np.asarray(centres, dtype=np.float64)


def _has_remark(element: ET.Element, text: str) -> bool:
    expected = " ".join(text.split())
    return any(
        " ".join((remark.text or "").split()) == expected
        for remark in element.findall(_Q + "Remark")
    )


def _build_document(
    spectrum: Spectrum,
    *,
    export_metadata: N42ExportMetadata | None,
) -> tuple[ET.Element, str]:
    counts_unit = spectrum.counts_unit
    if counts_unit != "counts":
        # N42 ChannelData is "the number of counts per channel" and carries no
        # unit or variance; a reader would take these values for raw counts.
        raise ValueError(
            "N42 ChannelData holds counts per channel, but this spectrum's values are "
            f"{counts_unit}. Export the spectrum before normalization, or use CSV, which "
            "keeps normalized values, their variances and the operation history."
        )
    if bool(spectrum.metadata.get("calibration_stale")):
        raise ValueError("N42 export refuses a stale energy calibration")
    if not np.all(np.isfinite(spectrum.counts)) or np.any(spectrum.counts < 0):
        raise ValueError("N42 ChannelData requires finite, non-negative counts")
    elapsed_s = _positive_metadata_number(spectrum, "elapsed_s")
    live_time_s = _positive_metadata_number(spectrum, "live_time_s")
    if elapsed_s is None or live_time_s is None:
        raise ValueError("N42 export requires positive elapsed_s and live_time_s metadata")
    if live_time_s > elapsed_s * (1.0 + 1e-9):
        raise ValueError("N42 live_time_s cannot exceed elapsed_s")
    started = spectrum.metadata.get("n42_start_datetime") or spectrum.metadata.get("created_utc")
    if not isinstance(started, str) or not started.strip():
        raise ValueError("N42 export requires a measurement start timestamp")
    metadata = export_metadata or n42_export_metadata_from_spectrum(spectrum)
    calibration_kind, calibration_values = _export_calibration(spectrum)

    root = ET.Element(
        _Q + "RadInstrumentData",
        {"n42DocUUID": str(uuid4()), "n42DocDateTime": _utc_now()},
    )
    _sub(root, "RadInstrumentDataCreatorName", _CREATOR_NAME)
    instrument = ET.SubElement(root, _Q + "RadInstrumentInformation", {"id": "Instrument-1"})
    _sub(instrument, "RadInstrumentManufacturerName", metadata.instrument_manufacturer)
    _sub(instrument, "RadInstrumentIdentifier", metadata.instrument_identifier)
    _sub(instrument, "RadInstrumentModelName", metadata.instrument_model)
    _sub(instrument, "RadInstrumentDescription", metadata.instrument_description)
    _sub(instrument, "RadInstrumentClassCode", metadata.instrument_class)
    version = ET.SubElement(instrument, _Q + "RadInstrumentVersion")
    _sub(version, "RadInstrumentComponentName", "Software")
    _sub(version, "RadInstrumentComponentVersion", _version.__version__)

    detector = ET.SubElement(root, _Q + "RadDetectorInformation", {"id": "Detector-1"})
    _sub(detector, "RadDetectorName", metadata.detector_name)
    _sub(detector, "RadDetectorCategoryCode", metadata.detector_category)
    _sub(detector, "RadDetectorKindCode", metadata.detector_kind)
    _sub(detector, "RadDetectorDescription", metadata.detector_description)

    calibration = ET.SubElement(root, _Q + "EnergyCalibration", {"id": "EnergyCalibration-1"})
    if spectrum.energy_unit == "keVee":
        _sub(calibration, "Remark", _KEVEE_REMARK)
    # Also marks the document as not using the 0.9.9-and-earlier convention.
    _sub(calibration, "Remark", _CHANNEL_CONVENTION_REMARK)
    _sub(calibration, calibration_kind, _format_values(calibration_values))
    calibration_date = _calibration_datetime(spectrum)
    if calibration_date:
        _sub(calibration, "CalibrationDateTime", calibration_date)

    measurement_id = "Measurement-1"
    measurement = ET.SubElement(root, _Q + "RadMeasurement", {"id": measurement_id})
    _sub(measurement, "MeasurementClassCode", metadata.measurement_class)
    _sub(measurement, "StartDateTime", started.strip())
    _sub(measurement, "RealTimeDuration", _duration(elapsed_s))
    spectrum_element = ET.SubElement(
        measurement,
        _Q + "Spectrum",
        {
            "id": "Spectrum-1",
            "energyCalibrationReference": "EnergyCalibration-1",
            "radDetectorInformationReference": "Detector-1",
        },
    )
    _sub(spectrum_element, "LiveTimeDuration", _duration(live_time_s))
    compressed, compression = _encode_counts(spectrum.counts)
    attributes = {"compressionCode": compression} if compression != "None" else {}
    _sub(spectrum_element, "ChannelData", _format_values(compressed), **attributes)
    return root, measurement_id


def _export_calibration(spectrum: Spectrum) -> tuple[str, np.ndarray]:
    """Describe the spectrum's displayed bin-centre energies in N42.42 terms.

    The displayed axis (``x`` on an energy axis, otherwise ``energy_kev``) is
    what the workbench and the native CSV keep, so the exported calibration
    must reproduce it: a reader taking each channel's energy as the midpoint
    of its N42 start and end energies gets these centres back.  A quadratic
    centre sequence (raw channels, crops, complete rebin groups) is written as
    channel-start CoefficientValues; anything else, such as a rebin with a
    shorter last group, as EnergyBoundaryValues.
    """
    centres = spectrum.x if spectrum.axis_unit == "keV" else spectrum.energy_kev
    if centres is None:
        reasons = _metadata_text_list(spectrum, "import_warnings")
        detail = f" ({' '.join(reasons)})" if reasons else ""
        raise ValueError(f"N42 export requires an applied energy calibration{detail}")
    centres = np.asarray(centres, dtype=np.float64)
    if len(centres) < 2:
        raise ValueError("N42 energy export requires at least two spectrum bins")
    if not np.all(np.isfinite(centres)) or np.any(np.diff(centres) <= 0):
        raise ValueError("N42 energy calibration must be finite and strictly increasing")
    tolerance = _CENTRE_TOLERANCE * max(1.0, float(np.max(np.abs(centres))))

    raw_boundaries = spectrum.metadata.get("energy_calibration_boundaries_kev")
    if isinstance(raw_boundaries, list | tuple):
        # An imported boundary list is written back unchanged while it still
        # describes this spectrum's bins.
        boundaries = np.asarray(raw_boundaries, dtype=np.float64)
        if (
            boundaries.shape == (len(centres) + 1,)
            and np.all(np.isfinite(boundaries))
            and np.all(boundaries >= 0)
            and np.all(np.diff(boundaries) > 0)
            and _reproduces(centres, (boundaries[:-1] + boundaries[1:]) / 2.0, tolerance)
        ):
            return "EnergyBoundaryValues", boundaries

    indices = np.arange(len(centres), dtype=np.float64)
    best: tuple[float, np.ndarray] | None = None
    for candidate in _centre_polynomial_candidates(spectrum, centres):
        fitted = np.polynomial.polynomial.polyval(indices, candidate)
        error = float(np.max(np.abs(fitted - centres)))
        if not error <= tolerance or (best is not None and error >= best[0]):
            continue
        coefficients = _channel_start_coefficients(candidate)
        edges = np.polynomial.polynomial.polyval(
            np.arange(len(centres) + 1, dtype=np.float64),
            coefficients,
        )
        if np.all(np.isfinite(edges)) and np.all(np.diff(edges) > 0):
            best = (error, coefficients)
    if best is not None:
        return "CoefficientValues", best[1]
    return "EnergyBoundaryValues", _boundaries_for_centres(centres, tolerance)


def _centre_polynomial_candidates(spectrum: Spectrum, centres: np.ndarray) -> list[np.ndarray]:
    """Quadratics in the exported channel index that may give the bin centres.

    The retained calibration, rebased to the exported channel indices, comes
    first so exact coefficients survive unchanged; least-squares linear and
    quadratic fits cover derived axes such as complete rebin groups.
    """
    candidates: list[np.ndarray] = []
    retained = _retained_coefficients(spectrum)
    coordinates = np.asarray(spectrum.x, dtype=np.float64)
    steps = np.diff(coordinates)
    if retained is not None and np.allclose(steps, steps[0], rtol=1e-10, atol=1e-12):
        offset = coordinates[0]
        scale = steps[0]
        c0, c1, c2 = retained
        candidates.append(
            np.asarray(
                (
                    c0 + c1 * offset + c2 * offset**2,
                    c1 * scale + 2.0 * c2 * offset * scale,
                    c2 * scale**2,
                ),
                dtype=np.float64,
            )
        )
    indices = np.arange(len(centres), dtype=np.float64)
    # Three points always fit a quadratic, so it must also explain a fourth.
    for degree in (1, 2) if len(centres) >= 4 else (1,):
        fitted = np.polynomial.polynomial.polyfit(indices, centres, degree)
        candidates.append(np.pad(fitted, (0, 3 - len(fitted))))
    return [candidate for candidate in candidates if np.all(np.isfinite(candidate))]


def _retained_coefficients(spectrum: Spectrum) -> np.ndarray | None:
    nested = spectrum.metadata.get("energy_calibration")
    raw: object = None
    scale = 1.0
    if isinstance(nested, Mapping):
        raw = nested.get("coefficients_kev")
        reference = nested.get("fingerprint")
        reference_binning = reference.get("binning") if isinstance(reference, Mapping) else None
        current_binning = spectrum.metadata.get("binning")
        if (
            isinstance(reference_binning, int)
            and not isinstance(reference_binning, bool)
            and isinstance(current_binning, int)
            and not isinstance(current_binning, bool)
        ):
            scale = 2.0 ** (current_binning - reference_binning)
    if not isinstance(raw, list | tuple):
        raw = spectrum.metadata.get("energy_calibration_coefficients_kev")
    if not isinstance(raw, list | tuple) or not 1 <= len(raw) <= 3:
        return None
    try:
        coefficients = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    coefficients = coefficients * np.power(scale, np.arange(len(coefficients)))
    return np.pad(coefficients, (0, 3 - len(coefficients)))


def _boundaries_for_centres(centres: np.ndarray, tolerance: float) -> np.ndarray:
    """Return non-negative boundaries whose midpoints are the given centres.

    With one boundary chosen, b[i + 1] = 2 c[i] - b[i] fixes the rest.  The
    first one is the start edge of the quadratic through the first three
    centres (a line through two when the third is also the last), so a
    quadratic run of bins (a rebin before its shorter last group) gets its
    exact edges and only the last end edge absorbs the difference.  If that
    cannot give increasing boundaries, the boundaries fall halfway between
    neighbouring centres, which only approximates uneven spacing.
    """
    if len(centres) >= 4:
        curvature = (centres[2] - 2.0 * centres[1] + centres[0]) / 2.0
        slope = centres[1] - centres[0] - curvature
    else:
        slope = centres[1] - centres[0]
    first = centres[0] - slope / 2.0
    signs = np.where(np.arange(len(centres) + 1) % 2 == 0, 1.0, -1.0)
    alternating = np.concatenate(([0.0], np.cumsum(-2.0 * signs[:-1] * centres)))
    boundaries = signs * (first + alternating)
    if not (
        np.all(np.isfinite(boundaries))
        and np.all(np.diff(boundaries) > 0)
        and _reproduces(centres, (boundaries[:-1] + boundaries[1:]) / 2.0, tolerance)
    ):
        midpoints = (centres[:-1] + centres[1:]) / 2.0
        boundaries = np.concatenate(
            (
                [centres[0] - (midpoints[0] - centres[0])],
                midpoints,
                [centres[-1] + (centres[-1] - midpoints[-1])],
            )
        )
    if np.any(boundaries < 0) or np.any(np.diff(boundaries) <= 0):
        raise ValueError("N42 energy boundaries must be non-negative and strictly increasing")
    return np.asarray(boundaries, dtype=np.float64)


def _reproduces(expected: np.ndarray, actual: np.ndarray, tolerance: float) -> bool:
    return bool(np.all(np.isfinite(actual)) and np.max(np.abs(actual - expected)) <= tolerance)


def _metadata_text_list(spectrum: Spectrum, name: str) -> list[str]:
    value = spectrum.metadata.get(name)
    if not isinstance(value, list | tuple):
        return []
    return [str(item) for item in value if isinstance(item, str) and item.strip()]


def _encode_counts(counts: np.ndarray) -> tuple[np.ndarray, str]:
    raw = np.asarray(counts, dtype=np.float64)
    compressed: list[float] = []
    index = 0
    while index < len(raw):
        if raw[index] != 0:
            compressed.append(float(raw[index]))
            index += 1
            continue
        stop = index + 1
        while stop < len(raw) and raw[stop] == 0:
            stop += 1
        compressed.extend((0.0, float(stop - index)))
        index = stop
    if len(compressed) < len(raw):
        return np.asarray(compressed, dtype=np.float64), "CountedZeroes"
    return raw, "None"


def _write_validated(path: Path, root: ET.Element) -> None:
    ET.indent(root, space="  ")
    payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    _validated_root(payload)
    with path.open("xb") as output:
        output.write(payload)
        output.write(b"\n")


def _double_list(text: str | None, *, field: str) -> np.ndarray:
    raw = text or ""
    try:
        values = np.fromstring(raw, sep=" ", dtype=np.float64)
    except ValueError as exc:
        raise N42ValidationError(f"{field} contains invalid numeric values") from exc
    tokens = raw.split()
    if len(values) != len(tokens) or not len(values) or not np.all(np.isfinite(values)):
        raise N42ValidationError(f"{field} must contain a finite numeric list")
    return values


def _duration_child(element: ET.Element, name: str) -> float:
    value = _child_text(element, name)
    match = _DURATION_RE.fullmatch(value)
    if match is None:
        raise N42ValidationError(f"{name} is not a supported ISO 8601 duration")
    seconds = sum(
        float(match.group(field) or 0) * factor
        for field, factor in (("days", 86400), ("hours", 3600), ("minutes", 60), ("seconds", 1))
    )
    if not math.isfinite(seconds) or seconds < 0:
        raise N42ValidationError(f"{name} must be a finite non-negative duration")
    return seconds


def _duration(seconds: float) -> str:
    return f"PT{_number(seconds)}S"


def _child_text(element: ET.Element, name: str) -> str:
    child = element.find(_Q + name)
    return (child.text or "").strip() if child is not None else ""


def _instrument_metadata(element: ET.Element | None) -> dict[str, object]:
    if element is None:
        return {}
    return {
        "id": element.get("id", ""),
        "manufacturer": _child_text(element, "RadInstrumentManufacturerName"),
        "identifier": _child_text(element, "RadInstrumentIdentifier"),
        "model": _child_text(element, "RadInstrumentModelName"),
        "description": _child_text(element, "RadInstrumentDescription"),
        "class": _child_text(element, "RadInstrumentClassCode"),
    }


def _detector_metadata(element: ET.Element) -> dict[str, object]:
    return {
        "id": element.get("id", ""),
        "name": _child_text(element, "RadDetectorName"),
        "category": _child_text(element, "RadDetectorCategoryCode"),
        "kind": _child_text(element, "RadDetectorKindCode"),
        "description": _child_text(element, "RadDetectorDescription"),
    }


def _positive_metadata_number(spectrum: Spectrum, name: str) -> float | None:
    value = spectrum.metadata.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _calibration_datetime(spectrum: Spectrum) -> str:
    value = spectrum.metadata.get("energy_calibration_datetime")
    if isinstance(value, str) and value.strip():
        return value.strip()
    nested = spectrum.metadata.get("energy_calibration")
    if isinstance(nested, Mapping):
        updated = nested.get("updated_utc")
        if isinstance(updated, str) and updated.strip():
            return updated.strip()
    return ""


def _fit_description(spec: PeakFitSpec, result: PeakFitResult) -> str:
    return (
        f"{spec.peak_count} Gaussian peak(s), {spec.background} background, "
        f"{result.statistic} statistic; reduced chi-square {result.reduced_chi_square:.6g}."
    )


def _energy_width(spectrum: Spectrum, center: float, width: float) -> float | None:
    low = spectrum.energy(center - width / 2.0)
    high = spectrum.energy(center + width / 2.0)
    if low is None or high is None:
        return None
    return abs(high - low)


def _mapping_text(mapping: Mapping[object, object], key: str, default: str) -> str:
    value = mapping.get(key)
    return str(value).strip() if isinstance(value, str) and value.strip() else default


def _sub(parent: ET.Element, name: str, text: str, **attributes: str) -> ET.Element:
    element = ET.SubElement(parent, _Q + name, attributes)
    element.text = text
    return element


def _format_values(values: np.ndarray) -> str:
    return " ".join(_number(float(value)) for value in values)


def _number(value: float) -> str:
    return format(float(value), ".17g")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


__all__ = [
    "N42ExportMetadata",
    "N42ValidationError",
    "export_n42_peak_fit",
    "export_n42_spectrum",
    "load_n42_spectra",
    "n42_export_metadata_from_spectrum",
    "validate_n42",
]
