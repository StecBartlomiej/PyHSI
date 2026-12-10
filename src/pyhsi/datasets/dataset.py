from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
from jaxtyping import Array, Int16, Num

from pyhsi.datasets import metadata as md
from pyhsi.io import envi, npy


class Dataset(NamedTuple):
    cube: Num[Array, "height width bands"]
    ground_truth: Int16[Array, "height width"]
    metadata: md.Metadata


def load_dataset(cube_path: Path, labels_path: Path) -> Dataset:
    cube, metadata = _load_cube(cube_path)
    gt = _load_gt(labels_path)
    _check_size(cube, gt)
    return Dataset(cube, gt, metadata)


def _load_cube(cube_path: Path) -> tuple[Num[Array, "height width bands"], md.Metadata]:
    file_ext = cube_path.suffix

    known_ext = [".hdr"]

    if file_ext == known_ext[0]:
        cube, envi_header = envi.load(cube_path)
        metadata = md.from_envi(envi_header, cube_path.stem)
        return cube, metadata
    raise ValueError(f"Unknown extenstions for cube_path: got {file_ext} expected [{known_ext}]")


def _load_gt(labels_path: Path) -> Int16[Array, "height width"]:
    file_ext = labels_path.suffix

    known_ext = [".npy"]

    if file_ext == known_ext[0]:
        raw = npy.load(labels_path)
        gt = raw.astype(jnp.int16)

        # The cast must not change any label, e.g. by truncating floats or wrapping large values
        if not jnp.issubdtype(raw.dtype, jnp.integer) or not jnp.array_equal(gt, raw):
            raise ValueError(
                f"Ground truth must be integer labels that fit in int16: {labels_path}"
            )

        if len(gt.shape) != 2:
            raise RuntimeError(
                f"Read ground truth file with dim != 2: got {gt.shape} in file: {labels_path};"
                "expected ['height width']"
            )
        return gt
    raise ValueError(f"Unknown extenstions for cube_path: got {file_ext} expected [{known_ext}]")


def _check_size(cube: Num[Array, "height width bands"], gt: Int16[Array, "height width"]) -> None:
    if cube.shape[:2] != gt.shape:
        raise ValueError(
            f"Ground truth size {gt.shape} does not match cube size {cube.shape[:2]}; "
            "expected both to be (height, width)"
        )
