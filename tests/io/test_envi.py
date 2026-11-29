import io

import numpy as np
import pytest

from pyhsi.io import envi

# Different sizes in every dimension, so that mixed up axes are caught
HEIGHT, WIDTH, BANDS = 3, 4, 5

# (height, width, bands) -> on-disk layout
FROM_BIP_AXES = {"bsq": (2, 0, 1), "bil": (0, 2, 1), "bip": (0, 1, 2)}

# ENVI type code -> NumPy type, without the 64-bit types
DATA_TYPES = {
    1: np.uint8,
    2: np.int16,
    3: np.int32,
    4: np.float32,
    6: np.complex64,
    12: np.uint16,
    13: np.uint32,
}


def make_header(**overrides):
    """Build header text. Use underscores for spaces in keys, None removes an entry."""
    entries = {
        "samples": WIDTH,
        "lines": HEIGHT,
        "bands": BANDS,
        "data_type": 2,
        "interleave": "bsq",
    } | overrides
    lines = [f"{k.replace('_', ' ')} = {v}" for k, v in entries.items() if v is not None]
    return "\n".join(["ENVI", *lines]) + "\n"


def parse(text):
    return envi.parse_header(io.StringIO(text))


def make_cube(dtype=np.int16):
    return np.arange(HEIGHT * WIDTH * BANDS).reshape(HEIGHT, WIDTH, BANDS).astype(dtype)


def write_envi(directory, cube, type_code=2, interleave="bsq", byte_order=0, header_offset=0):
    """Write a (height, width, bands) cube as 'image.hdr' and 'image.img'."""
    header_path = directory / "image.hdr"
    header_path.write_text(
        make_header(
            data_type=type_code,
            interleave=interleave,
            byte_order=byte_order,
            header_offset=header_offset,
        )
    )

    file_dtype = cube.dtype.newbyteorder(">" if byte_order else "<")
    data = cube.transpose(FROM_BIP_AXES[interleave]).astype(file_dtype)
    (directory / "image.img").write_bytes(b"\xff" * header_offset + data.tobytes())

    return header_path


# Header parsing


def test_parse_required_entries():
    header = parse(make_header())

    assert (header.height, header.width, header.bands) == (HEIGHT, WIDTH, BANDS)
    assert header.data_type == np.int16
    assert header.interleave == "bsq"
    assert header.byte_order == 0
    assert header.header_offset == 0
    assert header.wavelength is None
    assert header.extra == {}


def test_parse_optional_and_extra_entries():
    header = parse(make_header(byte_order=1, header_offset=128, sensor_type="AVIRIS"))

    assert header.byte_order == 1
    assert header.header_offset == 128
    assert header.extra == {"sensor type": "AVIRIS"}


def test_parse_ignores_case_whitespace_and_comments():
    text = """ENVI
; a comment

  Samples=4
LINES   =   3
Bands = 5
Data Type = 4
Interleave = BIL
"""
    header = parse(text)

    assert (header.height, header.width, header.bands) == (3, 4, 5)
    assert header.data_type == np.float32
    assert header.interleave == "bil"


def test_parse_braced_values():
    text = make_header() + (
        "description = {Single line}\nband names = {a = 1,\n b = 2}\nsensor type = AVIRIS\n"
    )
    extra = parse(text).extra

    assert extra["description"] == "Single line"
    assert extra["band names"] == "a = 1, b = 2"
    assert extra["sensor type"] == "AVIRIS"


def test_parse_wavelength():
    text = make_header() + "wavelength = {\n 400.0, 450.5,\n 500, 550.0, 600.0}\n"
    header = parse(text)

    np.testing.assert_allclose(header.wavelength, [400.0, 450.5, 500.0, 550.0, 600.0])
    assert "wavelength" not in header.extra


def test_parse_wavelength_count_mismatch_raises():
    with pytest.raises(ValueError, match="Expected 5 wavelengths, got 3"):
        parse(make_header() + "wavelength = {400, 500, 600}\n")


@pytest.mark.parametrize("key", ["samples", "lines", "bands", "data_type", "interleave"])
def test_parse_missing_required_entry_raises(key):
    with pytest.raises(ValueError, match="Missing required"):
        parse(make_header(**{key: None}))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"lines": 0}, "must be positive"),
        ({"data_type": 7}, "Unsupported ENVI data type"),
        ({"interleave": "abc"}, "Unsupported interleave"),
        ({"byte_order": 2}, "Byte order"),
    ],
)
def test_parse_invalid_value_raises(overrides, message):
    with pytest.raises(ValueError, match=message):
        parse(make_header(**overrides))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "Missing 'ENVI'"),
        ("NOT ENVI\n", "Missing 'ENVI'"),
        ("ENVI\nno separator\n", "key = value"),
        ("ENVI\nwavelength = {1, 2,\n", "Unclosed"),
    ],
)
def test_parse_malformed_header_raises(text, message):
    with pytest.raises(ValueError, match=message):
        parse(text)


def test_read_header_from_file(tmp_path):
    path = tmp_path / "image.hdr"
    path.write_text(make_header())

    assert envi.read_header(path) == parse(make_header())


# Loading


@pytest.mark.parametrize("byte_order", [0, 1])
@pytest.mark.parametrize("interleave", FROM_BIP_AXES)
@pytest.mark.parametrize("type_code", DATA_TYPES)
def test_load(tmp_path, type_code, interleave, byte_order):
    cube = make_cube(DATA_TYPES[type_code])
    path = write_envi(tmp_path, cube, type_code, interleave, byte_order)

    loaded, header = envi.load(path)

    assert loaded.dtype == cube.dtype
    assert header.interleave == interleave
    np.testing.assert_array_equal(loaded, cube)


@pytest.mark.parametrize("interleave", FROM_BIP_AXES)
def test_load_skips_header_offset(tmp_path, interleave):
    cube = make_cube()
    path = write_envi(tmp_path, cube, interleave=interleave, header_offset=7)

    np.testing.assert_array_equal(envi.load(path)[0], cube)


def test_load_converts_float64_to_float32(tmp_path):
    cube = make_cube(np.float64)
    path = write_envi(tmp_path, cube, type_code=5)

    loaded, header = envi.load(path)

    assert header.data_type == np.float64
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, cube)


@pytest.mark.parametrize(("type_code", "dtype"), [(14, np.int64), (15, np.uint64)])
def test_load_64_bit_integers_raises(tmp_path, type_code, dtype):
    path = write_envi(tmp_path, make_cube(dtype), type_code)

    with pytest.raises(ValueError, match="jax_enable_x64"):
        envi.load(path)


@pytest.mark.parametrize(
    ("header_name", "data_name"),
    [
        ("image.hdr", "image"),
        ("image.hdr", "image.dat"),
        ("image.hdr", "image.IMG"),
        ("image.img.hdr", "image.img"),
    ],
)
def test_load_finds_data_file(tmp_path, header_name, data_name):
    cube = make_cube()
    header_path = write_envi(tmp_path, cube).rename(tmp_path / header_name)
    (tmp_path / "image.img").rename(tmp_path / data_name)

    np.testing.assert_array_equal(envi.load(header_path)[0], cube)


def test_load_explicit_data_path(tmp_path):
    cube = make_cube()
    header_path = write_envi(tmp_path, cube)
    data_path = (tmp_path / "image.img").rename(tmp_path / "other.bin")

    np.testing.assert_array_equal(envi.load(header_path, data_path)[0], cube)


def test_load_missing_data_file_raises(tmp_path):
    header_path = write_envi(tmp_path, make_cube())
    (tmp_path / "image.img").unlink()

    with pytest.raises(FileNotFoundError, match="No data file"):
        envi.load(header_path)


def test_load_truncated_data_file_raises(tmp_path):
    header_path = write_envi(tmp_path, make_cube())
    data_path = tmp_path / "image.img"
    data_path.write_bytes(data_path.read_bytes()[:-1])

    with pytest.raises(ValueError, match="too small"):
        envi.load(header_path)
