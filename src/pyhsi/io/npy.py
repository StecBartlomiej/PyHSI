from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Num


def load(path: Path) -> Num[Array, "..."]:
    """Load a .npy file as a JAX array of any shape, e.g. a (height, width, bands) cube or a
    (height, width) ground truth map.

    The dtype from the file is kept, except for 64-bit types without jax_enable_x64: floats are
    converted to 32-bit, and integers too if their values fit.
    """
    array = np.load(path, allow_pickle=False)
    if not isinstance(array, np.ndarray):
        raise ValueError(f"{path} holds several arrays, .npz files are not supported yet")

    dtype = jax.dtypes.canonicalize_dtype(array.dtype)

    if array.dtype.kind in "iu" and dtype != array.dtype and array.size:
        info = np.iinfo(dtype)

        if array.min() < info.min or array.max() > info.max:
            raise ValueError(
                f"Values of {array.dtype} data do not fit in {dtype}, enable jax_enable_x64"
            )

    return jnp.asarray(array)
