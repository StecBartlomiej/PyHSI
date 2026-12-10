from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pymatreader
from jaxtyping import Array, Num


def load(path: Path, variable_name: str | None = None) -> Num[Array, "..."]:
    if path.suffix != ".mat":
        raise ValueError(f"Expected file with '.mat' extension: got {path}")

    variable_names = [variable_name] if variable_name is not None else None
    data_dict = pymatreader.read_mat(path, variable_names=variable_names)

    # scipy-backed reads (MAT v5 and older) include metadata keys like '__header__'
    data_dict = {k: v for k, v in data_dict.items() if not k.startswith("__")}

    if len(data_dict) != 1:
        raise ValueError(
            f"Expected exactly 1 variable in {path}, found {len(data_dict)}: "
            f"{list(data_dict)}. Use `variable_name` to select one."
        )

    img_data_np = next(iter(data_dict.values()))
    if not isinstance(img_data_np, np.ndarray):
        raise ValueError(f"Expected numpy array, got {type(img_data_np)}")

    img_data = jnp.asarray(img_data_np)
    return img_data
