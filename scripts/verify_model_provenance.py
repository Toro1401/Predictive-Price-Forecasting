"""Check the recorded upstream model snapshot without importing ML libraries."""
from pathlib import Path
import hashlib
import json


def normalized(data):
    return data.replace(b"\r\n", b"\n").rstrip() + b"\n"


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/"upstream-model.json").read_text(encoding="utf-8"))
    expected = {"model/__init__.py", "model/kronos.py", "model/module.py"}
    if set(manifest["files"]) != expected:
        raise ValueError("The provenance manifest must cover the three model files")
    mismatches = []
    for name, record in manifest["files"].items():
        actual = hashlib.sha256(normalized((root/name).read_bytes())).hexdigest()
        if actual != record["normalized_sha256"]:
            mismatches.append(name)
    if mismatches:
        print("FAIL: model differs from the recorded snapshot:", ", ".join(mismatches))
        return 1
    print("PASS: three model sources match the recorded normalized snapshot")
    print("Upstream revision:", manifest["revision"])
    print("This checks local integrity; it does not fetch upstream, load weights or validate forecasts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
