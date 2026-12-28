"""Mises à jour : quelle version est proposée, et comment elle remplace l'ancienne."""

import hashlib
import io
import json
import urllib.error
import zipfile

import pytest

from simplecut import __version__, update
from simplecut.core.model import ProjectError


@pytest.fixture
def github(monkeypatch, tmp_path):
    """Un faux GitHub : une adresse, une réponse."""
    monkeypatch.setenv("SIMPLECUT_DATA", str(tmp_path / "data"))
    pages = {}

    def urlopen(request, timeout):
        page = pages.get(request.full_url)
        if page is None:
            raise urllib.error.HTTPError(request.full_url, 404, "", {}, None)
        if isinstance(page, Exception):
            raise page
        return io.BytesIO(page)

    monkeypatch.setattr(update.urllib.request, "urlopen", urlopen)
    return pages


def publish(pages, version, files):
    assets = []
    for name, data in files.items():
        url = f"https://x/{name}"
        pages[url] = data
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        assets.append(
            {"name": name, "size": len(data), "browser_download_url": url, "digest": digest}
        )
    data = {"tag_name": f"v{version}", "body": "- Du neuf", "assets": assets}
    pages[update._LATEST] = json.dumps(data).encode()


def test_only_a_newer_version_is_offered(github):
    publish(github, "1.10.0", {"SimpleCut-1.10.0-installation.exe": b"exe"})
    found = update.look("1.9.3", update.SETUP)
    assert (found.version, found.notes, found.size) == ("1.10.0", "- Du neuf", 3)
    assert update.look("1.10.0", update.SETUP) is None
    assert update.look("2.0.0", update.SETUP) is None
    assert update.look("1.9.3", update.FOLDER).url == ""  # rien pour cette installation
    assert update.look("1.9.3", "").url == ""


def test_what_goes_wrong_is_said(github):
    with pytest.raises(ProjectError, match="Aucune version"):
        update.look()
    github[update._LATEST] = urllib.error.URLError("coupé")
    with pytest.raises(ProjectError, match="pas de connexion"):
        update.look()
    github[update._LATEST] = b"[]"
    with pytest.raises(ProjectError, match="Vérification impossible"):
        update.look()


def test_a_damaged_download_is_refused(github):
    publish(github, "9.0.0", {"a-installation.exe": b"x" * 1000})
    release = update.look("1.0.0", update.SETUP)
    parts = []
    file = update.fetch(release, parts.append)
    assert file.read_bytes() == b"x" * 1000 and parts[-1] == 1
    assert update.fetch(release, parts.append, lambda: True) is None
    github[release.url] = b"y" * 1000
    with pytest.raises(ProjectError, match="abîmé"):
        update.fetch(release, parts.append)
    assert not file.exists()


def archive(path, version, files):
    with zipfile.ZipFile(path, "w") as package:
        text = f'[project]\nname = "simplecut"\nversion = "{version}"\ndependencies = ["neuf>=2"]\n'
        package.writestr("pyproject.toml", text)
        for name, data in files.items():
            package.writestr(name, data)
    return path


def test_a_folder_becomes_the_new_version(tmp_path):
    folder = tmp_path / "SimpleCut"
    (folder / "simplecut/ui").mkdir(parents=True)
    (folder / ".venv").mkdir()
    for name in ("pyproject.toml", "simplecut/__main__.py", "simplecut/ui/vieux.py"):
        (folder / name).write_text("ancien")
    (folder / ".venv/garde").write_text("ancien")
    (folder / "mon montage.scut").write_text("à moi")
    files = {"simplecut/__main__.py": "neuf", "simplecut/ui/neuf.py": "neuf"}
    asked = []
    fresh = update.prepare_folder(
        archive(tmp_path / "a.zip", "2.0.0", files), "2.0.0", asked.append
    )
    assert asked == [["neuf>=2"]]
    assert (folder / "simplecut/__main__.py").read_text() == "ancien"  # rien avant la fermeture
    update.replace_folder(fresh, folder)
    assert (folder / "simplecut/__main__.py").read_text() == "neuf"
    assert (folder / "simplecut/ui/neuf.py").exists()
    assert not (folder / "simplecut/ui/vieux.py").exists()
    assert (folder / ".venv/garde").exists() and (folder / "mon montage.scut").exists()
    assert not fresh.exists()


def test_a_wrong_archive_changes_nothing(tmp_path):
    good = {"simplecut/__main__.py": "x"}
    for name, version, files in (("a.zip", "1.0.0", good), ("b.zip", "2.0.0", {})):
        with pytest.raises(ProjectError, match="attendue"):
            update.prepare_folder(archive(tmp_path / name, version, files), "2.0.0", print)
    (tmp_path / "c.zip").write_bytes(b"rien")
    with pytest.raises(ProjectError, match="impossible"):
        update.prepare_folder(tmp_path / "c.zip", "2.0.0", print)


def test_this_version_has_its_notes():
    text = (update.root() / "NOUVEAUTES.md").read_text(encoding="utf-8")
    assert f"## {__version__}\n" in text
