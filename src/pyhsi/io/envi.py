import io
import os
from pathlib import Path
from typing import Literal, NamedTuple, cast, get_args

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Num

Interleave = Literal["bsq", "bil", "bip"]

# https://www.nv5geospatialsoftware.com/docs/ENVIHeaderFiles.html
_ENVI_DTYPE = {
    1: np.uint8,
    2: np.int16,
    3: np.int32,
    4: np.float32,
    5: np.float64,
    6: np.complex64,
    9: np.complex128,
    12: np.uint16,
    13: np.uint32,
    14: np.int64,
    15: np.uint64,
}

_TO_BIP_AXES = {"bsq": (1, 2, 0), "bil": (0, 2, 1), "bip": (0, 1, 2)}

_DATA_SUFFIXES = ("", ".img", ".dat", ".raw", ".bsq", ".bil", ".bip")


class EnviHeader(NamedTuple):
    height: int  # "lines" in the header
    width: int  # "samples" in the header
    bands: int
    data_type: np.dtype
    interleave: Interleave
    byte_order: int  # 0 - little endian, 1 - big endian
    header_offset: int  # bytes to skip at the start of the data file
    wavelength: Float[Array, " bands"] | None  # band centers, unit in extra["wavelength units"]
    extra: dict[str, str]  # all remaining entries, e.g. "wavelength" or "file type"


def parse_header(text: io.TextIOBase) -> EnviHeader:
    first_line = text.readline().strip()
    if first_line != "ENVI":
        raise ValueError(f"Missing 'ENVI' string on the first line, got {first_line!r}")

    entries = _parse_entries(text)

    required = ("lines", "samples", "bands", "data type", "interleave")
    missing = [key for key in required if key not in entries]
    if missing:
        raise ValueError(f"Missing required header entries: {missing}")

    height, width, bands = (int(entries.pop(key)) for key in ("lines", "samples", "bands"))
    if min(height, width, bands) < 1:
        raise ValueError(
            f"Dimensions must be positive, got lines={height} samples={width} bands={bands}"
        )

    type_code = int(entries.pop("data type"))
    if type_code not in _ENVI_DTYPE:
        raise ValueError(f"Unsupported ENVI data type: {type_code}")

    interleave = entries.pop("interleave").lower()
    if interleave not in get_args(Interleave):
        raise ValueError(f"Unsupported interleave: {interleave!r}")

    byte_order = int(entries.pop("byte order", 0))
    if byte_order not in (0, 1):
        raise ValueError(f"Byte order must be 0 or 1, got {byte_order}")

    header_offset = int(entries.pop("header offset", 0))

    wavelength = None
    if "wavelength" in entries:
        wavelength = jnp.array([float(v) for v in entries.pop("wavelength").split(",")])
        if wavelength.shape != (bands,):
            raise ValueError(f"Expected {bands} wavelengths, got {wavelength.shape[0]}")

    return EnviHeader(
        height=height,
        width=width,
        bands=bands,
        data_type=np.dtype(_ENVI_DTYPE[type_code]),
        interleave=cast(Interleave, interleave),  # validated above
        byte_order=byte_order,
        header_offset=header_offset,
        wavelength=wavelength,
        extra=entries,
    )


def _parse_entries(text: io.TextIOBase) -> dict[str, str]:
    """Parse 'key = value' lines. Values in braces may span multiple lines."""
    entries: dict[str, str] = {}
    lines = iter(text)
    for line in lines:
        line = line.strip()
        if not line or line.startswith(";"):
            continue

        key, separator, value = line.partition("=")
        if not separator:
            raise ValueError(f"Expected 'key = value', got {line!r}")

        key = key.strip().lower()
        value = value.strip()

        if value.startswith("{"):
            parts = [value]
            while "}" not in parts[-1]:
                next_line = next(lines, None)
                if next_line is None:
                    raise ValueError(f"Unclosed '{{' in header entry {key!r}")
                parts.append(next_line.strip())
            value = " ".join(parts).removeprefix("{").rsplit("}", maxsplit=1)[0].strip()

        entries[key] = value

    return entries


def read_header(path: str | os.PathLike) -> EnviHeader:
    with open(path, encoding="utf-8", errors="replace") as file:
        return parse_header(file)


def load(
    header_path: str | os.PathLike, data_path: str | os.PathLike | None = None
) -> tuple[Num[Array, "height width bands"], EnviHeader]:
    """Load an ENVI image as a (height, width, bands) JAX array.

    If data_path is not given, it is searched for next to the header. 64-bit floating point data
    is converted to 32-bit unless JAX has x64 enabled.
    """
    header = read_header(header_path)
    data_path = _find_data_file(Path(header_path)) if data_path is None else Path(data_path)

    # JAX would silently wrap large 64-bit integers
    dtype = jax.dtypes.canonicalize_dtype(header.data_type)
    if header.data_type.kind in "iu" and dtype != header.data_type:
        raise ValueError(f"Loading {header.data_type} data requires jax_enable_x64")

    file_dtype = header.data_type.newbyteorder(">" if header.byte_order else "<")
    sizes = (header.height, header.width, header.bands)
    to_bip = _TO_BIP_AXES[header.interleave]
    file_shape = tuple(sizes[axis] for axis in np.argsort(to_bip))

    expected = header.header_offset + int(np.prod(sizes)) * file_dtype.itemsize
    actual = data_path.stat().st_size
    if actual < expected:
        raise ValueError(f"{data_path} is too small: expected {expected} bytes, got {actual}")

    raw = np.memmap(
        data_path, dtype=file_dtype, mode="r", offset=header.header_offset, shape=file_shape
    )
    # Copying reorders the axes, fixes the byte order and converts the dtype
    if header.interleave == "bsq":
        # Transposing the whole file at once is very cache unfriendly, so go row by row
        cube = np.empty(sizes, dtype=dtype)
        for row in range(header.height):
            cube[row] = np.array(raw[:, row, :]).T
    else:
        cube = np.array(raw.transpose(to_bip), dtype=dtype, order="C")

    return jax.device_put(cube), header


def _find_data_file(header_path: Path) -> Path:
    # Covers both "image.hdr" -> "image.img" and "image.img.hdr" -> "image.img"
    base = header_path.with_suffix("")
    for suffix in _DATA_SUFFIXES:
        for variant in (suffix, suffix.upper()):
            candidate = base.with_name(base.name + variant)
            if candidate != header_path and candidate.is_file():
                return candidate

    raise FileNotFoundError(f"No data file found for {header_path}, pass data_path explicitly")
