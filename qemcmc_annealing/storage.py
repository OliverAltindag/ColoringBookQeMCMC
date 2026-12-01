"""Atomic publication of immutable run files."""
from __future__ import annotations
import json
import os
import tempfile

def atomic_create_json(path, data):
    """Publish a complete file without replacing any existing result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.pending_', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, sort_keys=True, separators=(',', ':'), allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        # Windows rename fails if the destination exists. On POSIX, hard-link
        # creation supplies the same atomic no-replace property.
        if os.name == 'nt':
            os.rename(name, path)
        else:
            os.link(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
