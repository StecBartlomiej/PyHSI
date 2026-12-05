import jax


def pytest_report_header(config):
    devices = ", ".join(d.device_kind for d in jax.devices())
    return f"jax {jax.__version__}, backend: {jax.default_backend()}, devices: {devices}"
