#!/usr/bin/env python3
"""Check built distribution contents and record the exact source commit."""

import hashlib
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path


def main() -> None:
    wheels = list(Path("dist").glob("*.whl"))
    sources = list(Path("dist").glob("*.tar.gz"))
    assert len(wheels) == len(sources) == 1, "Build into a clean dist/ directory"
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = set(wheel.namelist())
        for path in (
            "nano_verl/cli.py",
            "nano_verl/evidence/__main__.py",
            "nano_verl/evidence/evidence.schema.json",
            "nano_verl/static/index.html",
            "nano_verl/static/app.js",
            "nano_verl/static/style.css",
        ):
            assert path in names, f"Wheel missing {path}"
        assert not any(name.endswith((".pt", ".safetensors")) for name in names)
    with tarfile.open(sources[0]) as archive:
        assert any(name.endswith("/pyproject.toml") for name in archive.getnames())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in wheels + sources}
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    manifest = {
        "schema_version": 1,
        "source_commit": commit,
        "source_dirty": dirty,
        "artifacts": hashes,
        "validation_scope": "package-contents; see CI and separate integration evidence",
    }
    output = Path("dist/build-manifest.json")
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    hashes[output.name] = hashlib.sha256(output.read_bytes()).hexdigest()
    Path("dist/SHA256SUMS").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    )
    print(f"Package contents and checksums verified: {commit}")


if __name__ == "__main__":
    main()
