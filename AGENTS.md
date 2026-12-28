# Testing

- Run the full suite from the repository root with `.venv/bin/python -m pytest`.
  The project configuration runs it with eight workers.
- For a focused check, pass the test file or node ID and use `-n 0` to avoid
  starting a worker pool for a small selection.
