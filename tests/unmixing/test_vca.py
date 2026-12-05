import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyhsi.unmixing.endmembers import vca

N_PIXELS, N_BANDS, N_ENDMEMBERS = 500, 50, 3
SNR_THRESHOLD = 15 + 10 * np.log10(N_ENDMEMBERS)

# Noise levels chosen to land well above (~55 dB) and below (~15 dB) the threshold.
HIGH_SNR_NOISE, LOW_SNR_NOISE = 1e-3, 0.1
BRANCHES = pytest.mark.parametrize(
    "noise", [HIGH_SNR_NOISE, LOW_SNR_NOISE], ids=["high_snr", "low_snr"]
)


@pytest.fixture
def endmembers():
    return jax.random.uniform(jax.random.key(0), (N_ENDMEMBERS, N_BANDS))


def make_cube(endmembers, noise):
    """Linear mixtures with the pure pixels at indices 0..N_ENDMEMBERS-1."""
    abundances = jax.random.dirichlet(jax.random.key(1), 3 * jnp.ones(N_ENDMEMBERS), (N_PIXELS,))
    abundances = abundances.at[:N_ENDMEMBERS].set(jnp.eye(N_ENDMEMBERS))
    return abundances @ endmembers + noise * jax.random.normal(
        jax.random.key(2), (N_PIXELS, N_BANDS)
    )


@pytest.mark.parametrize("n_endmembers", [1, N_BANDS])
def test_invalid_n_endmembers_raises(endmembers, n_endmembers):
    with pytest.raises(ValueError):
        vca.transform(make_cube(endmembers, HIGH_SNR_NOISE), n_endmembers)


@pytest.mark.parametrize(
    ("noise", "above_threshold"), [(HIGH_SNR_NOISE, True), (LOW_SNR_NOISE, False)]
)
def test_snr_estimation_selects_branch(endmembers, noise, above_threshold):
    snr = vca.snr_estimation(make_cube(endmembers, noise), N_ENDMEMBERS)

    assert (snr > SNR_THRESHOLD) == above_threshold


@BRANCHES
def test_output_shapes(endmembers, noise):
    M, indices = vca.transform(make_cube(endmembers, noise), N_ENDMEMBERS)

    assert M.shape == (N_ENDMEMBERS, N_BANDS)
    assert indices.shape == (N_ENDMEMBERS,)


@BRANCHES
def test_finds_pure_pixels(endmembers, noise):
    _, indices = vca.transform(make_cube(endmembers, noise), N_ENDMEMBERS)

    assert sorted(indices.tolist()) == list(range(N_ENDMEMBERS))


@BRANCHES
def test_recovers_endmember_signatures(endmembers, noise):
    M, indices = vca.transform(make_cube(endmembers, noise), N_ENDMEMBERS)

    # Pure pixel i has signature endmembers[i], so indices give the matching order.
    np.testing.assert_allclose(M, endmembers[indices], atol=4 * noise)
