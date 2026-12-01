import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


# normalize all values for each band seperatly
@jax.jit
def z_score(cube: Float[Array, "*shape Bands"]) -> Float[Array, "*shape Bands"]:
    axis = tuple(range(cube.ndim - 1))
    mean = jnp.mean(cube, axis=axis)
    std = jnp.std(cube, axis=axis)
    eps = 1e-8
    new_cube = (cube - mean) / (std + eps)
    return new_cube


# Per pixel normalization accross bands
@jax.jit
def snv(cube: Float[Array, "*shape Bands"]) -> Float[Array, "*shape Bands"]:
    mean = jnp.mean(cube, axis=-1, keepdims=True)
    std = jnp.std(cube, axis=-1, keepdims=True)
    eps = 1e-8
    new_cube = (cube - mean) / (std + eps)
    return new_cube
