import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyhsi.unmixing.abundances.fcls import fcls

N_PIXELS, N_BANDS, N_ENDMEMBERS = 100, 20, 4


@pytest.fixture
def endmembers():
    return jax.random.uniform(jax.random.key(0), (N_ENDMEMBERS, N_BANDS))


@pytest.fixture
def abundances():
    return jax.random.dirichlet(jax.random.key(1), jnp.ones(N_ENDMEMBERS), (N_PIXELS,))


def test_output_shape(endmembers, abundances):
    assert fcls(endmembers, abundances @ endmembers).shape == (N_PIXELS, N_ENDMEMBERS)


def test_recovers_noise_free_abundances(endmembers, abundances):
    estimated = fcls(endmembers, abundances @ endmembers)

    np.testing.assert_allclose(estimated, abundances, atol=1e-3)


def test_pure_pixels_are_one_hot(endmembers):
    estimated = fcls(endmembers, endmembers)

    np.testing.assert_allclose(estimated, np.eye(N_ENDMEMBERS), atol=1e-3)


def test_constraints_hold_on_noisy_data(endmembers, abundances):
    noise = 0.1 * jax.random.normal(jax.random.key(2), (N_PIXELS, N_BANDS))
    estimated = fcls(endmembers, abundances @ endmembers + noise)

    assert jnp.all(estimated >= 0)
    np.testing.assert_allclose(estimated.sum(axis=1), 1.0, atol=1e-5)


def test_single_endmember(endmembers):
    cube = jax.random.uniform(jax.random.key(3), (N_PIXELS, N_BANDS))

    np.testing.assert_allclose(fcls(endmembers[:1], cube), 1.0, atol=1e-5)
