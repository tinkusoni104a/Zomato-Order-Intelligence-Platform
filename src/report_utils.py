"""Small helpers for writing Markdown reports and hashing artefacts."""
import hashlib
from pathlib import Path


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(str(h).replace("|", "\\|") for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


class Report:
    """Append-only Markdown report: Report(path, title).add(text) / .table(headers, rows)."""

    def __init__(self, path, title: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(f"# {title}\n\n", encoding="utf-8")

    def add(self, text: str = "") -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    def table(self, headers, rows) -> None:
        self.add(md_table(headers, rows))