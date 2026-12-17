from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt

from pyhsi.datasets import dataset as ds
from pyhsi.transforms import pca
from pyhsi.unmixing.abundances import fcls
from pyhsi.unmixing.endmembers import vca
from pyhsi.viz.composites import false_color_pca

parent_dir = Path("~/Documents/pavia_uni/").expanduser()
cube_path = parent_dir / "paviaU.mat"
gt_path = parent_dir / "paviaU_7gt.mat"


if __name__ == "__main__":
    data: ds.Dataset = ds.load_dataset(cube_path, gt_path)

    H, W, B = data.cube.shape

    cube_rgb = false_color_pca(data.cube)
    plt.imshow(cube_rgb)
    plt.show()

    flat_cube = data.cube.reshape((H * W, B)).astype(jnp.float32)

    pca_dim = 10
    pca_state = pca.fit(flat_cube, pca_dim)
    cube_pca = pca.transform(pca_state, flat_cube)

    pca_1 = cube_pca[:, 0]
    pca_1_img = pca_1.reshape(H, W)

    plt.imshow(pca_1_img)
    plt.show()

    n_endmembers = 5
    endmembers, idx = vca.transform(flat_cube, n_endmembers)

    for i in range(n_endmembers):
        plt.plot(endmembers[i, :], label=f"{i}")
    plt.legend()
    plt.show()

    abundances = fcls.fcls(endmembers, flat_cube)

    heat_maps = abundances.reshape(H, W, n_endmembers)

    for i in range(n_endmembers):
        plt.imshow(heat_maps[:, :, i], label=f"{i}", cmap="viridis", vmin=0.0, vmax=1.0)
        plt.colorbar()
        plt.show()
