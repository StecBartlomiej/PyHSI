import io
import math

import jax
import numpy as np
import pytest

from pyhsi.datasets import metadata
from pyhsi.io import envi

FULL_HEADER = """ENVI
description = {Test image}
samples = 4
lines = 3
bands = 3
data type = 2
interleave = bsq
wavelength units = Micrometers
wavelength = {0.4, 0.5, 0.6}
fwhm = {0.01, 0.01, 0.02}
bbl = {1, 0, 1}
reflectance scale factor = 10000
data ignore value = -9999
map info = {UTM, 1.0, 1.0, 500000.0, 4000000.0, 30.0, 30.0, 33, North, WGS-84, units=Meters}
"""

MINIMAL_HEADER = "ENVI\nsamples = 4\nlines = 3\nbands = 3\ndata type = 2\ninterleave = bsq\n"


def parse(text):
    return envi.parse_header(io.StringIO(text))


def test_from_envi_full_header():
    meta = metadata.from_envi(parse(FULL_HEADER), name="test")

    assert meta.spectral.wavelengths == (0.4, 0.5, 0.6)
    assert meta.spectral.unit is metadata.WavelengthUnit.MICROMETERS
    assert meta.spectral.fwhm == (0.01, 0.01, 0.02)
    assert meta.spectral.good_bands == (True, False, True)

    assert meta.encoding.gain == pytest.approx((1e-4,) * 3)
    assert meta.encoding.offset == (0.0,) * 3
    assert meta.encoding.ignore_value == -9999.0

    assert meta.geo.origin == (500000.0, 4000000.0)
    assert meta.geo.pixel_size == (30.0, 30.0)
    assert meta.geo.crs == "UTM, 33, North, WGS-84, units=Meters"

    assert dict(meta.extras) == {"description": "Test image"}


def test_from_envi_minimal_header():
    meta = metadata.from_envi(parse(MINIMAL_HEADER), name="test")
    assert (meta.spectral, meta.encoding, meta.geo) == (None, None, None)
    assert dict(meta.extras) == {}


WKT = 'PROJCS["WGS 84 / UTM zone 33N", GEOGCS["WGS 84"]]'
ROUND_TRIP_HEADERS = [
    FULL_HEADER,
    MINIMAL_HEADER,
    MINIMAL_HEADER + "wavelength = {400, 500, 600}\n",
    MINIMAL_HEADER + "map info = {Arbitrary, 1, 1, 0, 0, 1, 1}\n",
    MINIMAL_HEADER
    + "map info = {UTM, 1, 1, 0, 0, 1, 1}\n"
    + f"coordinate system string = {{{WKT}}}\n",
]


@pytest.mark.parametrize("header", ROUND_TRIP_HEADERS)
def test_envi_round_trip(header):
    meta = metadata.from_envi(parse(header), name="test")
    written = metadata.to_envi(meta, shape=(3, 4, 3), data_type=np.dtype(np.int16))
    assert metadata.from_envi(written, name="test") == meta


def test_envi_round_trip_with_x64():
    with jax.enable_x64(True):
        test_envi_round_trip(FULL_HEADER)


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        ("nm", metadata.WavelengthUnit.NANOMETERS),
        ("um", metadata.WavelengthUnit.MICROMETERS),
        ("Microns", metadata.WavelengthUnit.MICROMETERS),
        ("Unknown", metadata.WavelengthUnit.UNKNOWN),
    ],
)
def test_unit_spellings(text, unit):
    header = parse(MINIMAL_HEADER + f"wavelength units = {text}\nwavelength = {{1, 2, 3}}\n")
    assert metadata.from_envi(header, "test").spectral.unit is unit
    test_envi_round_trip(MINIMAL_HEADER + f"wavelength units = {text}\nwavelength = {{1, 2, 3}}\n")


def test_nan_ignore_value():
    header = parse(MINIMAL_HEADER + "data ignore value = NaN\n")
    assert metadata.from_envi(header, "test").encoding is None
    with pytest.raises(ValueError, match="NaN"):
        metadata.Encoding((1.0,), (0.0,), ignore_value=math.nan)


def test_rotated_map_info_stays_in_extras():
    text = MINIMAL_HEADER + "map info = {UTM, 1, 1, 0, 0, 1, 1, 33, North, rotation=30}\n"
    meta = metadata.from_envi(parse(text), "test")
    assert meta.geo is None
    assert "rotation=30" in meta.extras["map info"]
    test_envi_round_trip(text)


def test_metadata_is_hashable():
    meta = metadata.from_envi(parse(FULL_HEADER), name="test")
    assert hash(meta) == hash(metadata.from_envi(parse(FULL_HEADER), name="test"))


def test_zero_reflectance_scale_factor_raises():
    with pytest.raises(ValueError, match="scale factor"):
        metadata.from_envi(parse(MINIMAL_HEADER + "reflectance scale factor = 0\n"), "test")


def test_missing_units_are_unknown():
    header = parse(MINIMAL_HEADER + "wavelength = {400, 500, 600}\n")
    spectral = metadata.from_envi(header, "test").spectral
    assert spectral.unit is metadata.WavelengthUnit.UNKNOWN
    with pytest.raises(ValueError, match="unknown"):
        spectral.to_nanometers()


def test_to_nanometers():
    spectral = metadata.from_envi(parse(FULL_HEADER), name="test").spectral.to_nanometers()
    assert spectral.unit is metadata.WavelengthUnit.NANOMETERS
    assert spectral.wavelengths == pytest.approx((400.0, 500.0, 600.0))
    assert spectral.fwhm == pytest.approx((10.0, 10.0, 20.0))
    assert spectral.good_bands == (True, False, True)


def test_geo_origin_from_reference_pixel():
    header = parse(MINIMAL_HEADER + "map info = {UTM, 3, 2, 100, 200, 10, 5, 33, North}\n")
    geo = metadata.from_envi(header, "test").geo
    assert geo.origin == (80.0, 205.0)
    assert geo.crs == "UTM, 33, North"


def test_geo_prefers_wkt_and_drops_arbitrary():
    header = parse(ROUND_TRIP_HEADERS[4])
    assert metadata.from_envi(header, "test").geo.crs == WKT
    header = parse(ROUND_TRIP_HEADERS[3])
    assert metadata.from_envi(header, "test").geo.crs is None


def test_non_length_units_stay_in_extras():
    header = parse(MINIMAL_HEADER + "wavelength units = Wavenumber\nwavelength = {1, 2, 3}\n")
    meta = metadata.from_envi(header, "test")
    assert meta.spectral is None
    assert meta.extras["wavelength units"] == "Wavenumber"
    assert "wavelength" in meta.extras

    written = metadata.to_envi(meta, shape=(3, 4, 3), data_type=np.dtype(np.int16))
    assert written.wavelength == (1.0, 2.0, 3.0)
    assert "wavelength" not in written.extra


def test_to_envi_rejects_wrong_band_count():
    meta = metadata.from_envi(parse(FULL_HEADER), name="test")
    with pytest.raises(ValueError, match="bands"):
        metadata.to_envi(meta, shape=(3, 4, 5), data_type=np.dtype(np.int16))


def test_extras_are_read_only():
    meta = metadata.Metadata(name="test", extras={"a": "1"})
    with pytest.raises(TypeError):
        meta.extras["a"] = "2"
