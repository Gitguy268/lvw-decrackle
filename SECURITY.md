# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private reporting form: <https://github.com/Gitguy268/lvw-decrackle/security/advisories/new>

Say what you found and how to reproduce it. You should get a reply within a week. Please give the fix time to ship before you publish details.

## Scope

The most useful reports are about:

- the download and decoding scripts (`fetch_sources.py`, `build_dataset.py`, `predict.py`), which pass downloaded files to ffmpeg;
- the GitHub Actions workflow in this repository.

The model changes audio and gives no guarantees: keep your original files.

## Supported versions

Only the latest version on the `main` branch and the newest model on Hugging Face are supported.
