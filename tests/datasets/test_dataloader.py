import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyhsi.datasets.dataloader import (
    DataLoader,
    extract_patches_indices,
    generate_patch_split_naive,
)
from pyhsi.datasets.dataset import Dataset
from pyhsi.datasets.metadata import Metadata

HEIGHT, WIDTH, BANDS = 7, 9, 4


def naive_patch_indices(centers, patch_size):
    """Row-major (y, x) indices of every patch, including ones outside the image."""
    half = patch_size // 2
    offsets = range(-half, half + 1)
    return np.array([[(y + dy, x + dx) for dy in offsets for dx in offsets] for y, x in centers])


@pytest.fixture
def dataset():
    # Every value is unique, so a pixel read from the wrong place is always noticed
    cube = jnp.arange(HEIGHT * WIDTH * BANDS).reshape(HEIGHT, WIDTH, BANDS)
    ground_truth = jnp.zeros((HEIGHT, WIDTH), dtype=jnp.int16)
    return Dataset(cube, ground_truth, Metadata(name="test"))


@pytest.fixture
def centers():
    """Pixels at least 2 away from the border, so patches up to 5x5 fit in the image."""
    return jnp.array([(y, x) for y in range(2, HEIGHT - 2) for x in range(2, WIDTH - 2)])


def test_patch_indices_of_single_center():
    patches = extract_patches_indices(jnp.array([[2, 5]]), patch_size=3)

    expected = [[[1, 4], [1, 5], [1, 6], [2, 4], [2, 5], [2, 6], [3, 4], [3, 5], [3, 6]]]
    np.testing.assert_array_equal(patches, expected)


@pytest.mark.parametrize("patch_size", [1, 3, 5])
def test_patch_indices_match_naive_loop(centers, patch_size):
    patches = extract_patches_indices(centers, patch_size)

    assert patches.shape == (len(centers), patch_size**2, 2)
    assert jnp.issubdtype(patches.dtype, jnp.integer)
    np.testing.assert_array_equal(patches, naive_patch_indices(centers.tolist(), patch_size))


def test_patch_indices_outside_image_are_kept():
    corners = [(0, 0), (HEIGHT - 1, WIDTH - 1)]
    patches = extract_patches_indices(jnp.array(corners), patch_size=3)

    np.testing.assert_array_equal(patches, naive_patch_indices(corners, 3))


@pytest.mark.parametrize("patch_size", [0, 2, 4])
def test_even_patch_size_raises(patch_size):
    with pytest.raises(ValueError, match="odd"):
        extract_patches_indices(jnp.array([[2, 2]]), patch_size)


@pytest.mark.parametrize("patch_size", [1, 3, 5])
def test_epoch_yields_patches_from_cube(dataset, centers, patch_size):
    loader = DataLoader(dataset, centers, batch_size=len(centers), patch_size=patch_size)
    (batch,) = loader.epoch()

    idx = naive_patch_indices(centers.tolist(), patch_size)
    np.testing.assert_array_equal(batch, np.asarray(dataset.cube)[idx[..., 0], idx[..., 1]])


@pytest.mark.parametrize(
    ("batch_size", "expected_sizes"),
    [(5, [5, 5, 5]), (4, [4, 4, 4, 3]), (15, [15]), (100, [15])],
)
def test_epoch_batch_sizes(dataset, centers, batch_size, expected_sizes):
    batches = list(DataLoader(dataset, centers, batch_size).epoch())

    assert [batch.shape for batch in batches] == [(size, 1, BANDS) for size in expected_sizes]


def epoch_pixels(loader, key=None):
    """All center pixels of an epoch, in order, for a loader with patch_size=1."""
    return np.concatenate([np.asarray(batch)[:, 0] for batch in loader.epoch(key)])


def test_epoch_without_key_keeps_order(dataset, centers):
    pixels = epoch_pixels(DataLoader(dataset, centers, batch_size=4))

    np.testing.assert_array_equal(pixels, dataset.cube[centers[:, 0], centers[:, 1]])


def test_epoch_with_key_visits_every_sample_once(dataset, centers):
    loader = DataLoader(dataset, centers, batch_size=4)
    ordered = epoch_pixels(loader)
    shuffled = epoch_pixels(loader, jax.random.key(0))

    assert not np.array_equal(shuffled, ordered)
    # Cube values grow with the pixel position, so sorting by the first band restores the order
    np.testing.assert_array_equal(shuffled[np.argsort(shuffled[:, 0])], ordered)


def test_epoch_shuffle_depends_only_on_key(dataset, centers):
    loader = DataLoader(dataset, centers, batch_size=4)
    first = epoch_pixels(loader, jax.random.key(0))

    np.testing.assert_array_equal(epoch_pixels(loader, jax.random.key(0)), first)
    assert not np.array_equal(epoch_pixels(loader, jax.random.key(1)), first)


# Not square, so swapped y and x are noticed. Fits 6 x 10 separate 3x3 patches
SPLIT_SHAPE = (20, 31, BANDS)


@pytest.mark.parametrize("patch_size", [1, 3, 5])
def test_split_patches_fit_in_image_and_do_not_overlap(patch_size):
    train, test = generate_patch_split_naive(SPLIT_SHAPE, patch_size, 0.25, jax.random.key(0))
    centers = np.concatenate([train, test])
    pixels = naive_patch_indices(centers.tolist(), patch_size).reshape(-1, 2)

    height, width, _ = SPLIT_SHAPE
    assert len(centers) == (height // patch_size) * (width // patch_size)
    assert np.all((pixels >= 0) & (pixels < (height, width)))
    # No pixel is used twice, so nothing leaks from test to train
    assert len(np.unique(pixels, axis=0)) == len(pixels)


@pytest.mark.parametrize(("test_ratio", "n_test"), [(0.25, 15), (0.5, 30), (0.75, 45)])
def test_split_sizes_follow_test_ratio(test_ratio, n_test):
    train, test = generate_patch_split_naive(SPLIT_SHAPE, 3, test_ratio, jax.random.key(0))

    assert train.shape == (60 - n_test, 2)
    assert test.shape == (n_test, 2)


def test_split_depends_only_on_key():
    first, _ = generate_patch_split_naive(SPLIT_SHAPE, 3, 0.25, jax.random.key(0))
    same, _ = generate_patch_split_naive(SPLIT_SHAPE, 3, 0.25, jax.random.key(0))
    other, _ = generate_patch_split_naive(SPLIT_SHAPE, 3, 0.25, jax.random.key(1))

    np.testing.assert_array_equal(same, first)
    assert not np.array_equal(other, first)


@pytest.mark.parametrize("patch_size", [0, 2])
def test_split_even_patch_size_raises(patch_size):
    with pytest.raises(ValueError, match="odd"):
        generate_patch_split_naive(SPLIT_SHAPE, patch_size, 0.25, jax.random.key(0))


@pytest.mark.parametrize("test_ratio", [-0.1, 0.0, 1.0, 1.5])
def test_split_ratio_out_of_range_raises(test_ratio):
    with pytest.raises(ValueError, match="range"):
        generate_patch_split_naive(SPLIT_SHAPE, 3, test_ratio, jax.random.key(0))
