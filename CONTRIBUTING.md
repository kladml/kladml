# Contributing to KladML

Thank you for your interest in contributing to KladML! We welcome contributions from the community to help make this project better.

## Code of Conduct

Please adhere to our Code of Conduct in all interactions with the community.

## Getting Started

1.  **Fork the repository** on GitHub.
2.  **Clone your fork** locally:
    ```bash
    git clone https://github.com/YOUR_USERNAME/kladml.git
    cd kladml
    ```
3.  **Set up the development environment**:
    ```bash
    # Create the environment using Mamba (Recommended for GPU support)
    mamba env create -f environment.yml
    mamba activate kladml

    # Install in editable mode
    pip install -e .
    ```

    Alternatively, using standard virtualenv (CPU-only or manual CUDA setup):
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    ```

## Development Workflow

1.  **Create a branch** for your feature or bugfix:
    ```bash
    git checkout -b feature/my-new-feature
    ```
2.  **Make your changes**. Use the KladML coding style (Standard Python recommendations, `black` formatting).
3.  **Run tests** to ensure no regressions:
    ```bash
    pytest
    ```
4.  **Lint your code**:
    ```bash
    ruff check .
    ```

## Submitting Changes

1.  **Commit your changes** with descriptive commit messages.
    - We follow [Conventional Commits](https://www.conventionalcommits.org/).
    - Example: `feat: add new timeseries evaluator` or `fix: resolve issue with loading configuration`.
2.  **Push to your fork**:
    ```bash
    git push origin feature/my-new-feature
    ```
3.  **Open a Pull Request** (PR) on the main repository.
    - Provide a clear title and description.
    - Link to any relevant issues.

## Reporting Bugs

If you find a bug, please open an issue on GitHub including:
- Steps to reproduce
- Expected behavior
- Actual behavior
- Environment details (OS, Python version, KladML version)

## Feature Requests

We welcome new ideas! Open an issue with the "enhancement" label to discuss your proposal before starting implementation.

## Documentation

The site is built by MkDocs and served by a Cloudflare Worker (`wrangler.jsonc`), at
`https://docs.kladml.marrusso.dev/`.

```bash
pip install -r requirements-docs.txt
mkdocs build --strict          # what CI runs on every pull request
mkdocs serve                   # local preview
npx wrangler deploy            # publish the contents of site/ to the Worker
```

A push to `main` that touches `docs/` publishes automatically once
`CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` exist as repository secrets; without them the
workflow only builds.
