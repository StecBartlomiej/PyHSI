from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int

from pyhsi.datasets.dataset import Dataset


@dataclass(frozen=True)
class DataLoader:
    dataset: Dataset
    indices: Int[Array, "samples 2"]
    batch_size: int
    patch_size: int = 1

    def epoch(self, key=None):
        indices = self.indices if key is None else jax.random.permutation(key, self.indices)
        samples = indices.shape[0]

        for start in range(0, samples, self.batch_size):
            centers = indices[start : (start + self.batch_size)]
            idx_patches = extract_patches_indices(centers, self.patch_size)
            patches = self.dataset.cube[idx_patches[:, :, 0], idx_patches[:, :, 1], :]
            yield patches


@dataclass(frozen=True)
class AllDataLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader


# Returns all indices (valid and invalid) for patches. Output size is dependend on patch_size
@jax.jit(static_argnames="patch_size")
def extract_patches_indices(
    centers: Int[Array, "samples 2"], patch_size: int
) -> Int[Array, "samples sq_patch_size 2"]:
    if patch_size % 2 == 0:
        raise ValueError(f"Expected 'patch_size' value to be odd number; got {patch_size}")

    step = patch_size // 2

    steps = jnp.arange(-step, step + 1)
    offsets = jnp.stack(jnp.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
    return centers[:, None, :] + offsets


def generate_patch_split_naive(
    shape: tuple[int, ...], patch_size: int, test_ratio: float, key
) -> tuple[Int[Array, "train_len 2"], Int[Array, "test_val 2"]]:
    if patch_size % 2 == 0:
        raise ValueError(f"Expected 'patch_size' value to be odd number; got {patch_size}")

    if test_ratio <= 0.0 or test_ratio >= 1.0:
        raise ValueError(f"Expected 'test_split' value to be in range (0.0; 1.0); got {test_ratio}")

    Y, X, _ = shape

    step = patch_size // 2
    x_grid = jnp.arange(step, X - step, step=patch_size)
    y_grid = jnp.arange(step, Y - step, step=patch_size)

    valid_centers = jnp.stack(jnp.meshgrid(y_grid, x_grid, indexing="ij"), axis=-1).reshape(-1, 2)

    train_length = int(jnp.floor(valid_centers.shape[0] * (1 - test_ratio)))

    perm_centers = jax.random.permutation(key, valid_centers, axis=0)

    train_centers = perm_centers[:train_length]
    test_centers = perm_centers[train_length:]

    return train_centers, test_centers
