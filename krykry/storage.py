"""Atomic immutable input records. Never replace a previously acquired record."""
import json, os, tempfile, hashlib
from pathlib import Path

def atomic_bytes(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".partial-")
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def atomic_json(path, obj):
    atomic_bytes(path,json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf-8"))

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def market_ready(data):
    try:
        m=json.loads((data/"market-meta.json").read_text())
        return ((data/"market.json").stat().st_size>0 and m["start"]=="2025-12-03"
                and m["requested_end"]=="2026-12-03" and m["actual_end"]>="2026-12-02")
    except (OSError,ValueError,KeyError): return False
