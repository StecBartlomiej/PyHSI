import numpy as np
import pytest

from pyhsi.io import npy


def save(tmp_path, array, name="array.npy"):
    path = tmp_path / name
    np.save(path, array)
    return path


@pytest.mark.parametrize(
    "array",
    [
        np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5),  # cube
        np.arange(3 * 4, dtype=np.uint8).reshape(3, 4),  # ground truth
        np.arange(3 * 4, dtype=np.int16).reshape(3, 4),
    ],
)
def test_round_trip(tmp_path, array):
    loaded = npy.load(save(tmp_path, array))
    assert loaded.dtype == array.dtype
    np.testing.assert_array_equal(np.asarray(loaded), array)


def test_float64_becomes_float32(tmp_path):
    loaded = npy.load(save(tmp_path, np.linspace(0, 1, 6).reshape(2, 3)))
    assert loaded.dtype == np.float32


def test_small_int64_becomes_int32(tmp_path):
    array = np.array([[0, 1], [2, 16]], dtype=np.int64)
    loaded = npy.load(save(tmp_path, array))
    assert loaded.dtype == np.int32
    np.testing.assert_array_equal(np.asarray(loaded), array)


def test_large_int64_raises(tmp_path):
    with pytest.raises(ValueError, match="do not fit"):
        npy.load(save(tmp_path, np.array([2**40], dtype=np.int64)))


def test_npz_raises(tmp_path):
    path = tmp_path / "arrays.npz"
    np.savez(path, a=np.zeros(2))
    with pytest.raises(ValueError, match=".npz"):
        npy.load(path)
