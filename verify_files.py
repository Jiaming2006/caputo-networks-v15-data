"""Verify the packaged files using only Python 3 and the standard library."""
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent
for directory in (root, root / "reproduction", root / "reproduction/replication/Caputo_L1_audit"):
    records = (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in records:
        expected, name = line.split("  ", 1)
        path = (directory / name).resolve()
        if directory not in path.parents or not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Missing or altered file: {name}")
    print(f"{directory.relative_to(root)}: {len(records)} checks passed")
