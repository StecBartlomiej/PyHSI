# pyhsi

Hyperspectral imaging algorithms and models, written in JAX for CPU and GPU.

## Setup

Requires Python 3.11+.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

Optional extras:

| Extra  | Contents                           |
|--------|------------------------------------|
| `cuda` | JAX with CUDA support              |
| `dl`   | Deep learning (equinox, optax)     |
| `dev`  | Tests and linting (pytest, ruff, pre-commit) |
| `all`  | Everything above                   |

For example: `pip install -e ".[all]"`

## Tests

```bash
pytest                # current default backend
scripts/test.sh       # CPU, then GPU if available
```

Shapes and dtypes are checked at runtime by jaxtyping and beartype on every run.

## Pre-commit

[pre-commit](https://pre-commit.com) runs ruff (lint and format) and basic file checks before each commit. Install the hooks once:

```bash
pre-commit install
```

If a hook changes a file, the commit stops: review, `git add` and commit again. To check every file:

```bash
pre-commit run --all-files
```
