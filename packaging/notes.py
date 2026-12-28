"""Écrit dans notes.md ce que NOUVEAUTES.md dit de cette version, et affiche son numéro."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def notes(text: str, version: str) -> str:
    found = re.search(rf"^## {re.escape(version)}\b.*?\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not found or not found[1].strip():
        raise SystemExit(f"NOUVEAUTES.md ne dit rien de la version {version}")
    return found[1].strip() + "\n"


if __name__ == "__main__":
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    text = notes((ROOT / "NOUVEAUTES.md").read_text(encoding="utf-8"), project["version"])
    Path("notes.md").write_text(text, encoding="utf-8")
    print(project["version"])
