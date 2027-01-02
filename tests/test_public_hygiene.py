"""Public release hygiene tests — ensures zero local paths, credentials, or stale artifacts in tracked files."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".pytest_cache", ".ruff_cache", "__pycache__", ".venv", "venv", "dist", "build"}

# Generic public-hygiene patterns (never embed private codenames or internal cluster paths).
HYGIENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local user home path", re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")),
    ("hardcoded OpenAI key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("hardcoded HF token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
)


def _iter_repo_files() -> list[Path]:
    self_path = Path(__file__).resolve()
    files: list[Path] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.resolve() == self_path:
            continue
        files.append(p)
    return sorted(files)


def test_public_release_hygiene_and_license_attribution() -> None:
    scanned = _iter_repo_files()
    assert len(scanned) >= 12
    violations: list[str] = []
    for path in scanned:
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT)
        for label, rx in HYGIENE_PATTERNS:
            for m in rx.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                violations.append(f"{rel}:{line_no}: [{label}] matched {m.group(0)!r}")
    assert not violations, "Public hygiene check failed:\n" + "\n".join(violations)

    # Verify license separation and upstream attribution exist.
    license_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    notice_txt = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "MIT License" in license_txt
    assert "Apache-2.0" in license_txt
    assert "celltype-vivo-nc-research-1.0" not in license_txt
    assert "Qwen/Qwen3.5-9B" in notice_txt
    assert "Alibaba Cloud" in notice_txt
    assert "legal@celltype.com" in notice_txt
    assert not (REPO_ROOT / "hf_bundle" / "__pycache__").exists(), "hf_bundle must not contain __pycache__ bytecode"
