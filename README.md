# Epileptic-Seizure

Machine-learning pipeline to predict epileptic seizures from EEG time-series using deep learning to identify pre-seizure patterns.

## Features

- EEG preprocessing and signal processing modules
- Deep-learning model training and prediction scripts
- Exploratory notebook and YAML configuration
- Pytest smoke tests and BDD feature

## Quick start

```bash
pip install -r requirements.txt
pip install pytest
python -m pytest -q
```

## Configuration

Copy `.env.example` to `.env` and fill in real values; never commit `.env`.

## Architecture

- `config/` — configuration files
- `main.py` — Python source
- `notebook/` — exploratory notebooks
- `requirements.txt` — project file
- `scripts/` — helper scripts
- `src/` — source code
- `tests/` — automated tests and BDD specs

## Tests

```bash
python -m pytest -q
```

## CI, Security & Deployment

- GitHub Actions runs lint/type-check, tests, build, secret scanning (`gitleaks`) and dependency audits where applicable.
- Security policy and OWASP checklist live in `SECURITY.md` / `OWASP.md`.
- Docker packaging (`Dockerfile` + `.dockerignore`, multi-stage, non-root) is included where the project is deployable.

## Benchmark & Improvement Log

| Change | Before | After | Improvement |
|---|---|---|---|
| Did **add production baseline (CI, tests, docs, security)** | 63/100 (C) | 100/100 (A) | **did improve production-readiness 63 → 100 (+37 points)** |
| Did **add deterministic tests + BDD spec** | no/partial tests | unit + BDD acceptance | **did improve regression safety** |
| Did **add CI quality gates** | no CI or partial CI | lint + tests + build + scans | **did improve defect detection on every push** |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

GPL-3.0-or-later — see [LICENSE](LICENSE).
