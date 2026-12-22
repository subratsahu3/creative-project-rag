"""Safe document loader and line-range-preserving chunker for Creative Project RAG."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
    ".next",
    "clips",
    "audio",
}

ALLOWED_EXTS = {".md", ".txt", ".tex", ".rst", ".bib", ".py", ".ts", ".js"}

SECRET_NAME_PATTERNS = re.compile(r"(^\.env|secret|credential|id_rsa|\.pem$|\.key$)", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    """Single indexed knowledge chunk with source provenance."""

    chunk_id: str
    source_path: str
    domain: str
    title: str
    start_line: int
    end_line: int
    text: str

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, str | int]) -> "Chunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            source_path=str(data["source_path"]),
            domain=str(data["domain"]),
            title=str(data["title"]),
            start_line=int(data["start_line"]),
            end_line=int(data["end_line"]),
            text=str(data["text"]),
        )


def _infer_domain(path: Path, root: Path) -> str:
    if root.is_file():
        return root.parent.name or "general"
    return root.name or "general"


def _infer_title(path: Path, text: str) -> str:
    for line in text.splitlines()[:16]:
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
        if stripped.startswith("\\title{"):
            raw = stripped[7:].rstrip("}").strip()
            raw = re.sub(r"\\textbf\{", "", raw).replace("\\\\", "").replace("}", "").strip()
            return raw.rstrip(": ")
    return path.stem.replace("_", " ").replace("-", " ").title()


def _is_safe_file(path: Path, max_bytes: int = 250_000) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() not in ALLOWED_EXTS:
        return False
    if SECRET_NAME_PATTERNS.search(path.name):
        return False
    try:
        if path.stat().st_size > max_bytes or path.stat().st_size == 0:
            return False
    except OSError:
        return False
    return True


def chunk_text(
    text: str,
    source_path: str,
    domain: str,
    title: str,
    max_chars: int = 900,
    overlap_lines: int = 2,
) -> list[Chunk]:
    """Split text into overlapping line-range-tracked chunks."""
    lines = text.splitlines()
    if not lines:
        return []

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    while start < len(lines):
        cur_chars = 0
        end = start
        while end < len(lines):
            ln_len = len(lines[end]) + 1
            if end > start and cur_chars + ln_len > max_chars:
                break
            cur_chars += ln_len
            end += 1

        body = "\n".join(lines[start:end]).strip()
        if len(body) >= 40:
            chunks.append(
                Chunk(
                    chunk_id=f"{domain}:{Path(source_path).name}:{idx}",
                    source_path=source_path,
                    domain=domain,
                    title=title,
                    start_line=start + 1,
                    end_line=end,
                    text=body,
                )
            )
            idx += 1

        if end >= len(lines):
            break
        start = max(start + 1, end - overlap_lines)
    return chunks


def load_and_chunk_sources(
    roots: list[Path],
    max_files: int = 180,
    max_chars: int = 900,
) -> list[Chunk]:
    """Walk source roots safely and return deduplicated chunks."""
    chunks: list[Chunk] = []
    seen_files: set[Path] = set()
    file_count = 0

    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            candidates = [root]
            base_root = root.parent
        else:
            candidates = []
            base_root = root
            for dirpath, dirnames, filenames in _walk_safe(root):
                dirnames[:] = [d for d in sorted(dirnames) if d not in EXCLUDED_DIRS]
                for name in sorted(filenames):
                    candidates.append(Path(dirpath) / name)

        for fpath in candidates:
            if file_count >= max_files:
                return chunks
            resolved = fpath.resolve()
            if resolved in seen_files or not _is_safe_file(fpath):
                continue
            seen_files.add(resolved)
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not text.strip():
                continue
            domain = _infer_domain(fpath, base_root)
            title = _infer_title(fpath, text)
            chunks.extend(
                chunk_text(
                    text=text,
                    source_path=str(resolved),
                    domain=domain,
                    title=title,
                    max_chars=max_chars,
                )
            )
            file_count += 1

    return chunks


def _walk_safe(root: Path):
    import os

    return os.walk(root)
