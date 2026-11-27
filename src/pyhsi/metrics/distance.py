import jax
import jax.numpy as jnp
from jaxtyping import Float, Num


@jax.jit
def sad_rad(
    x: Num[jax.Array, " bands"], y: Num[jax.Array, " bands"], eps: float = 1e-8
) -> Float[jax.Array, ""]:
    numerator = jnp.dot(x, y)
    denominator = jnp.linalg.norm(x) * jnp.linalg.norm(y)
    value = numerator / (denominator + eps)
    value = jnp.clip(value, -1.0, 1.0)
    return jnp.arccos(value)
