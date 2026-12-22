import subprocess

import pytest


@pytest.mark.parametrize("path", [
    ".venv/x", ".venv-causal/x", ".env", ".env.local", "config/app.yaml", "config.toml", "secrets/token",
    "server.pem", "server.key", ".claude/settings.json", "data/secom.data", "secom.zip", "models/best.joblib",
])
def test_private_paths_are_gitignored(path):
    assert subprocess.run(["git", "check-ignore", "-q", path]).returncode == 0
