from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def file_stamp(path: str | Path) -> str:
    """Cheap identity of a file: name, size and modification time."""
    path = Path(path)
    st = path.stat()
    return f"{path.name}:{st.st_size}:{st.st_mtime_ns}"


def digest(*items) -> str:
    """Stable SHA-1 over arrays, files (by content), scalars and nested containers."""
    h = hashlib.sha1()

    def feed(x) -> None:
        if x is None:
            h.update(b"\x00none")
        elif isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            h.update(f"nd{a.dtype.str}{a.shape}".encode())
            h.update(a.tobytes())
        elif isinstance(x, (bytes, bytearray)):
            h.update(bytes(x))
        elif isinstance(x, Path):
            if x.is_file():
                h.update(b"file")
                with open(x, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
            else:
                h.update(f"path:{x}".encode())
        elif isinstance(x, dict):
            h.update(f"{{{len(x)}".encode())
            for k in sorted(x, key=str):
                feed(str(k))
                feed(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(f"[{len(x)}".encode())
            for item in x:
                feed(item)
        elif dataclasses.is_dataclass(x) and not isinstance(x, type):
            feed(type(x).__name__)
            feed(dataclasses.asdict(x))
        else:
            h.update(f"{type(x).__name__}:{x!r}".encode())

    for item in items:
        feed(item)
    return h.hexdigest()


def video_fingerprint(video_paths: Iterable[str | Path]) -> list[str]:
    """Identity of a video set: the generator's manifest if there is one, else file stamps."""
    paths = [Path(p) for p in video_paths]
    if not paths:
        return []
    manifest = paths[0].parent / "manifest.json"
    if manifest.exists():
        try:
            return ["manifest:" + hashlib.sha256(manifest.read_bytes()).hexdigest()]
        except OSError:
            pass
    stamps = []
    for p in paths:
        try:
            stamps.append(file_stamp(p))
        except OSError:
            stamps.append(f"{p.name}:missing")
    return stamps


def slug(label: str) -> str:
    """Filesystem/URDF-safe lower-case name for a part label."""
    return re.sub(r"[^A-Za-z0-9]+", "_", str(label).strip()).strip("_").lower() or "part"
