# Aborted: infrastructure (sandbox could not start Python)

The repo .venv was a symlink to a folder outside the repo, which the macOS sandbox blocks, so the editor kernel could not start Python. Not an editor failure. Fixed by making .venv a real venv inside the repo; the run was redone under the same name.
