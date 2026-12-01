import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Num


@jax.jit
def to_reflectance(
    cube: Num[Array, "*shape bands"],
    dark: Num[Array, "*shape bands"],
    white: Num[Array, "*shape bands"],
) -> Float[Array, "*shape bands"]:
    dark = dark.astype(jnp.float32)
    return (cube.astype(jnp.float32) - dark) / (white.astype(jnp.float32) - dark)
