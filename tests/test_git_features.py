import subprocess

import pytest

from changeguard.git_features import extract, extract_with_history


def _git(repo, *args, env=None):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "dev@example.com")
    _git(tmp_path, "config", "user.name", "Dev")
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "initial import")
    (tmp_path / "core" / "a.py").write_text("x = 2\ny = 3\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "readme.md").write_text("hello\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "Fix bug in a.py")
    return tmp_path


def test_extract_metrics(repo):
    f = extract(repo, "HEAD")
    assert (f.la, f.ld, f.nf, f.nd, f.ns) == (3, 1, 2, 2, 2)
    assert f.fix == 1.0
    assert f.ndev == 1 and f.nuc == 1 and f.aexp == 1
    assert 0 < f.ent <= 1.0


def test_extract_root_commit(repo):
    f = extract(repo, "HEAD~1")
    assert f.la == 1 and f.aexp == 0 and f.fix == 0.0


def test_extract_with_history(repo):
    target, history = extract_with_history(repo, "HEAD", k=8)
    assert len(history) == 1 and history[0].message == "initial import"
    assert target.message == "Fix bug in a.py"
