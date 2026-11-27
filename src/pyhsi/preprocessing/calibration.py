import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Num


@jax.jit
def to_reflectance(
    cube: Num[Array, "... bands"], dark: Num[Array, " bands"], white: Num[Array, " bands"]
) -> Float[Array, "... bands"]:
    dark = dark.astype(jnp.float32)
    return (cube.astype(jnp.float32) - dark) / (white.astype(jnp.float32) - dark)
