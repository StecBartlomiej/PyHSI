from pyhsi.transforms import pca

import jax
import jax.numpy as jnp
from jaxtyping import Num, Float


@jax.jit
def false_color_pca(
    cube: Num[jax.Array, "height width bands"], clip_percentiles: tuple[float, float] = (0.5, 99.5)
) -> Float[jax.Array, "height width 3"]:
    H, W, B = cube.shape
    X = cube.reshape((H * W, B))

    pca_state = pca.fit(X, 3)
    X_rgb = pca.transform(pca_state, X)

    low, high = jnp.percentile(X_rgb, q=jnp.array(clip_percentiles), axis=0)
    X_rgb = jnp.clip(X_rgb, low, high)
    X_rgb = (X_rgb - low) / (high - low + 1e-12)

    cube_rgb = X_rgb.reshape(H, W, 3)
    return cube_rgb
