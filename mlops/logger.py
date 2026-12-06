import json
import logging
import logging.handlers
import os
import sys
from pathlib import Path

LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

TEXT_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(filename)s:%(lineno)d | "
    "%(classname)s.%(funcName)s | %(message)s"
)

# Standard LogRecord fields, so we can pick out the custom "extra" ones
_STD_FIELDS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message", "asctime", "classname",
}


class ClassNameFilter(logging.Filter):
    """Adds record.classname by looking for self/cls in the calling frame."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.classname = "-"
        frame = logging.currentframe()
        while frame:
            code = frame.f_code
            if (
                os.path.normcase(code.co_filename) == os.path.normcase(record.pathname)
                and code.co_name == record.funcName
            ):
                obj = frame.f_locals.get("self") or frame.f_locals.get("cls")
                if obj is not None:
                    record.classname = obj.__name__ if isinstance(obj, type) else type(obj).__name__
                break
            frame = frame.f_back
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "file": record.filename,
            "line": record.lineno,
            "class": getattr(record, "classname", "-"),
            "function": record.funcName,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():      # fields passed via extra={...}
            if key not in _STD_FIELDS:
                data[key] = value
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, default=str)


_configured = False


def setup_logging() -> None:
    global _configured
    if _configured:                      # avoids duplicate lines with uvicorn --reload
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(LOG_LEVEL)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(TEXT_FORMAT))

    text_file = logging.handlers.RotatingFileHandler(
        LOG_DIR / "app.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    text_file.setFormatter(logging.Formatter(TEXT_FORMAT))

    json_file = logging.handlers.RotatingFileHandler(
        LOG_DIR / "app.jsonl", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    json_file.setFormatter(JsonFormatter())

    for handler in (console, text_file, json_file):
        handler.addFilter(ClassNameFilter())
        root.addHandler(handler)

    # Keep noisy libraries quiet
    for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)