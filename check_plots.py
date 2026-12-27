"""Compare locally regenerated plots to reference SHA-256 values."""
import json, hashlib
from pathlib import Path
base = Path(__file__).resolve().parent / "reproduction"
expected = json.loads((base/"generated_hashes.json").read_text())
for name in ["figures/paired.pdf", "figures/diagnostics.pdf"]:
    blob = (base/name).read_bytes()
    if not blob.startswith(b"%PDF-"):
        raise ValueError("Not a PDF: "+name)
    digest = hashlib.sha256(blob).hexdigest()
    print(name, digest, "exact match" if digest == expected[name] else "bytes differ, compare software versions and numerical inputs")
