"""Image metadata that does not depend on the file format.

The metadata is split by what it describes, so a format or dataset fills only the groups it knows:
    SpectralInfo: what each band measures
    Encoding:     how stored values map to physical values
    GeoInfo:      where the image is on a map

Translations from and to file formats are at the end of the module.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType

import numpy as np

from pyhsi.io.envi import EnviHeader, Interleave


class WavelengthUnit(Enum):
    """The value is the factor that converts to nanometers, None when the unit is not known."""

    UNKNOWN = None
    NANOMETERS = 1.0
    MICROMETERS = 1e3
    MILLIMETERS = 1e6
    CENTIMETERS = 1e7
    METERS = 1e9


@dataclass(frozen=True)
class SpectralInfo:
    wavelengths: tuple[float, ...]  # band centers
    unit: WavelengthUnit  # unit of wavelengths and fwhm
    fwhm: tuple[float, ...] | None = None  # band widths
    good_bands: tuple[bool, ...] | None = None  # False marks noisy bands, e.g. water absorption

    def __post_init__(self):
        bands = len(self.wavelengths)
        for name in ("fwhm", "good_bands"):
            values = getattr(self, name)
            if values is not None and len(values) != bands:
                raise ValueError(f"Expected {bands} {name} values, got {len(values)}")

    def to_nanometers(self) -> "SpectralInfo":
        factor = self.unit.value
        if factor is None:
            raise ValueError("Wavelength unit is unknown, cannot convert to nanometers")
        return replace(
            self,
            wavelengths=tuple(w * factor for w in self.wavelengths),
            unit=WavelengthUnit.NANOMETERS,
            fwhm=None if self.fwhm is None else tuple(w * factor for w in self.fwhm),
        )


@dataclass(frozen=True)
class Encoding:
    """Physical value = stored value * gain + offset, per band."""

    gain: tuple[float, ...]
    offset: tuple[float, ...]
    ignore_value: float | None = None  # stored value that marks pixels without data

    def __post_init__(self):
        if len(self.gain) != len(self.offset):
            raise ValueError(f"Got {len(self.gain)} gains but {len(self.offset)} offsets")
        if self.ignore_value is not None and math.isnan(self.ignore_value):
            raise ValueError("NaN is always treated as no data, leave ignore_value as None")


@dataclass(frozen=True)
class GeoInfo:
    """Map position of a north-up image.

    Pixel (x, y), counted from the top-left corner of the image, is at map coordinates
    (origin[0] + x * pixel_size[0], origin[1] - y * pixel_size[1]).
    """

    origin: tuple[float, float]  # map coordinates of the image's top-left corner
    pixel_size: tuple[float, float]  # (x, y) in map units
    # Coordinate reference system as well-known text, or as the source names it
    crs: str | None = None


@dataclass(frozen=True)
class Metadata:
    name: str
    spectral: SpectralInfo | None = None
    encoding: Encoding | None = None  # None when the stored values are already physical
    geo: GeoInfo | None = None
    # Source entries without a typed field. Kept for saving and for people to read, library code
    # should not depend on them. They are not updated when the image changes, so e.g. per-band
    # entries go stale after band selection.
    extras: Mapping[str, str] = field(default_factory=dict, hash=False)

    def __post_init__(self):
        # Copy, so that later changes to the caller's dict do not leak in
        object.__setattr__(self, "extras", MappingProxyType(dict(self.extras)))

        if self.spectral is not None and self.encoding is not None:
            if len(self.spectral.wavelengths) != len(self.encoding.gain):
                raise ValueError(
                    f"Spectral info has {len(self.spectral.wavelengths)} bands, "
                    f"encoding has {len(self.encoding.gain)}"
                )


# ENVI ------------------------------------------------------------------------------------------

# Spellings of "wavelength units" that are lengths. Others, e.g. "Wavenumber" or "Index", are not.
_ENVI_UNITS = {
    "unknown": WavelengthUnit.UNKNOWN,
    "nanometers": WavelengthUnit.NANOMETERS,
    "nm": WavelengthUnit.NANOMETERS,
    "micrometers": WavelengthUnit.MICROMETERS,
    "um": WavelengthUnit.MICROMETERS,
    "microns": WavelengthUnit.MICROMETERS,
    "millimeters": WavelengthUnit.MILLIMETERS,
    "mm": WavelengthUnit.MILLIMETERS,
    "centimeters": WavelengthUnit.CENTIMETERS,
    "cm": WavelengthUnit.CENTIMETERS,
    "meters": WavelengthUnit.METERS,
    "m": WavelengthUnit.METERS,
}

_ENVI_UNIT_NAMES = {
    WavelengthUnit.UNKNOWN: "Unknown",
    WavelengthUnit.NANOMETERS: "Nanometers",
    WavelengthUnit.MICROMETERS: "Micrometers",
    WavelengthUnit.MILLIMETERS: "Millimeters",
    WavelengthUnit.CENTIMETERS: "Centimeters",
    WavelengthUnit.METERS: "Meters",
}


def from_envi(header: EnviHeader, name: str) -> Metadata:
    """Translate an ENVI header. Translated entries are removed from extras, the rest is kept."""
    extras = dict(header.extra)
    return Metadata(
        name=name,
        spectral=_spectral_from_envi(header, extras),
        encoding=_encoding_from_envi(header, extras),
        geo=_geo_from_envi(extras),
        extras=extras,
    )


def to_envi(
    metadata: Metadata,
    shape: tuple[int, int, int],
    data_type: np.dtype,
    interleave: Interleave = "bsq",
    byte_order: int = 0,
) -> EnviHeader:
    """Build an ENVI header for a (height, width, bands) cube described by metadata.

    Reading the result back with from_envi gives the same metadata, though the header entries may
    differ from the original file.
    """
    height, width, bands = shape
    extra = dict(metadata.extras)
    # Band centers in units that are not lengths, see _spectral_from_envi
    wavelength = _parse_floats(extra.pop("wavelength")) if "wavelength" in extra else None

    if (spectral := metadata.spectral) is not None:
        _check_bands("spectral info", len(spectral.wavelengths), bands)
        wavelength = spectral.wavelengths
        extra["wavelength units"] = _ENVI_UNIT_NAMES[spectral.unit]
        if spectral.fwhm is not None:
            extra["fwhm"] = _format_list(spectral.fwhm)
        if spectral.good_bands is not None:
            extra["bbl"] = _format_list(int(good) for good in spectral.good_bands)

    if (encoding := metadata.encoding) is not None:
        _check_bands("encoding", len(encoding.gain), bands)
        extra["data gain values"] = _format_list(encoding.gain)
        extra["data offset values"] = _format_list(encoding.offset)
        if encoding.ignore_value is not None:
            extra["data ignore value"] = str(encoding.ignore_value)

    if (geo := metadata.geo) is not None:
        projection = ["Arbitrary"]
        if geo.crs is not None and "[" in geo.crs:  # well-known text
            extra["coordinate system string"] = geo.crs
        elif geo.crs is not None:
            projection = [part.strip() for part in geo.crs.split(",")]
        # Reference pixel (1, 1) is the top-left corner of the image in ENVI
        name, *parameters = projection
        extra["map info"] = _format_list(
            [name, 1.0, 1.0, *geo.origin, *geo.pixel_size, *parameters]
        )

    return EnviHeader(
        height=height,
        width=width,
        bands=bands,
        data_type=np.dtype(data_type),
        interleave=interleave,
        byte_order=byte_order,
        header_offset=0,
        wavelength=wavelength,
        extra=extra,
    )


def _spectral_from_envi(header: EnviHeader, extras: dict[str, str]) -> SpectralInfo | None:
    if header.wavelength is None:
        return None

    unit = _ENVI_UNITS.get(extras.get("wavelength units", "unknown").lower())
    if unit is None:
        # Wavenumbers, frequencies or band indices, not wavelengths: keep them as they are
        extras["wavelength"] = _format_list(header.wavelength)
        return None

    extras.pop("wavelength units", None)
    fwhm = extras.pop("fwhm", None)
    bbl = extras.pop("bbl", None)
    return SpectralInfo(
        wavelengths=header.wavelength,
        unit=unit,
        fwhm=None if fwhm is None else _parse_floats(fwhm),
        good_bands=None if bbl is None else tuple(flag != 0 for flag in _parse_floats(bbl)),
    )


def _encoding_from_envi(header: EnviHeader, extras: dict[str, str]) -> Encoding | None:
    bands = header.bands
    if "data gain values" in extras:
        gain = _parse_floats(extras.pop("data gain values"))
    elif "reflectance scale factor" in extras:
        # Reflectance is stored multiplied by this factor
        factor = float(extras.pop("reflectance scale factor"))
        if factor == 0:
            raise ValueError("Reflectance scale factor must not be 0")
        gain = (1 / factor,) * bands
    else:
        gain = (1.0,) * bands

    if "data offset values" in extras:
        offset = _parse_floats(extras.pop("data offset values"))
    else:
        offset = (0.0,) * bands

    _check_bands("data gain values", len(gain), bands)
    _check_bands("data offset values", len(offset), bands)

    ignore_value = extras.pop("data ignore value", None)
    ignore_value = None if ignore_value is None else float(ignore_value)
    if ignore_value is not None and math.isnan(ignore_value):
        ignore_value = None  # NaN is always treated as no data
    encoding = Encoding(gain, offset, ignore_value)
    return None if encoding == Encoding((1.0,) * bands, (0.0,) * bands) else encoding


def _geo_from_envi(extras: dict[str, str]) -> GeoInfo | None:
    if "map info" not in extras or "rotation" in extras["map info"].lower():
        # Rotated images are not supported, their entries stay in extras as they are
        return None

    # Projection name, reference pixel (x, y) counted from 1, its map coordinates, pixel size,
    # then projection parameters such as zone, datum and units
    parts = [part.strip() for part in extras.pop("map info").split(",")]
    if len(parts) < 7:
        raise ValueError(f"Expected at least 7 'map info' values, got {len(parts)}")
    ref_x, ref_y, easting, northing, size_x, size_y = (float(part) for part in parts[1:7])

    crs = extras.pop("coordinate system string", None)
    if crs is None and parts[0].lower() != "arbitrary":
        crs = _format_list([parts[0], *parts[7:]])

    return GeoInfo(
        origin=(easting - (ref_x - 1) * size_x, northing + (ref_y - 1) * size_y),
        pixel_size=(size_x, size_y),
        crs=crs,
    )


def _check_bands(what: str, count: int, bands: int) -> None:
    if count != bands:
        raise ValueError(f"Expected {bands} bands in {what}, got {count}")


def _parse_floats(text: str) -> tuple[float, ...]:
    return tuple(float(value) for value in text.split(","))


def _format_list(values: Iterable[object]) -> str:
    # Same form as the values parse_header returns: comma separated, without braces
    return ", ".join(str(value) for value in values)
