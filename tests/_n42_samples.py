"""N42 test inputs shared by file parsing and workbench tests."""

N42 = "http://physics.nist.gov/N42/2011/N42"
_DEVIATION = (
    "<CoefficientValues>0 2 0</CoefficientValues>"
    "<EnergyValues>0 100 1000</EnergyValues>"
    "<EnergyDeviationValues>{deviation}</EnergyDeviationValues>"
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
