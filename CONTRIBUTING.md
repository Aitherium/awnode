# Contributing to awnode

**awnode** — lightweight local gateway for AitherOS — is published from the
AitherOS monorepo. Issues and pull requests are welcome.

## Setup & verification

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q
```

## Before you open a pull request

1. **Run the package test suite** (`pytest tests/ -q`) and verify every new check
   actually fails when your fix is reverted.
2. **Keep version metadata in lockstep** — `pyproject.toml` (`[project].version`)
   and `awnode/__init__.py` (`__version__`) must agree.
3. **State one weakness of your change** — an untested edge case, environment
   assumption, or limitation.

## License

Contributions to `awnode` are licensed under the **MIT + NO CLAUDE License
(MITNC-1.0)** (`LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for the full
terms, including the Section 2 exclusion and independent-user exception.
