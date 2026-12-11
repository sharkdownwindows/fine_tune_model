"""Configure bundled source and relative model paths for the receiving machine."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def local_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def paddle_cache_path(path):
    """Paddle 3 native model loading needs an ASCII path on this Windows build."""
    value = str(path)
    if os.name != "nt" or value.isascii():
        return value
    import ctypes
    buffer = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetShortPathNameW(value, buffer, len(buffer))
    if 0 < length < len(buffer) and buffer.value.isascii():
        return buffer.value
    raise ValueError("Paddle cannot load this Unicode model path. Extract the bundle into an ASCII path such as D:/header-test, or set PADDLE_PDX_CACHE_HOME to an ASCII cache path containing the supplied official_models folder.")


def configure():
    filename = ROOT / "cau-hinh-may-nay.json"
    config = json.loads(filename.read_text(encoding="utf-8")) if filename.is_file() else {}
    for value in config.get("dependency_paths", []):
        folder = str(local_path(value).resolve())
        if Path(folder).is_dir() and folder not in sys.path:
            sys.path.append(folder)
    source = str(ROOT / "source-goc")
    if source not in sys.path:
        sys.path.insert(0, source)
    cache = local_path(config.get("model_cache") or "models/paddle-cache").resolve()
    if not os.environ.get("PADDLE_PDX_CACHE_HOME"):
        os.environ["PADDLE_PDX_CACHE_HOME"] = paddle_cache_path(cache)
    # The BOS loader reuses the already supplied model directories; do not
    # refresh unpinned Hugging Face snapshots during a reproducibility test.
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
    # Paddle imports drawing fonts even for text-only inference. Use the system
    # font on Windows so a fresh model cache does not trigger a font download.
    if os.name == "nt":
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf"
        if font.is_file():
            os.environ.setdefault("PADDLE_PDX_LOCAL_FONT_FILE_PATH", str(font))
    return config
