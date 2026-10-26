"""Check release archives against canonical sources and exclude development files."""

import hashlib
import json
import os
from pathlib import Path
import tarfile
import zipfile

root = Path(__file__).resolve().parents[1]
artifacts = Path(os.environ.get("WLEARN_GEN_ARTIFACTS", root / "temp/artifacts"))
with tarfile.open(artifacts / "wlearn-gen-0.1.0.tgz") as tf:
    names = tf.getnames()
    assert not any(
        "/temp/" in n
        or "/node_modules/" in n
        or "/test/" in n
        or n.endswith(("MEMORY.md", "PLAN.md", "LOG.md"))
        for n in names
    )
    for name in [
        "wasm/gen.js",
        "dist/gen.js",
        "dist/gen.mjs",
        "index.d.ts",
        "README.md",
        *["src/" + p.name for p in (root / "js/src").glob("*.js")],
        *["csrc/" + p.name for p in (root / "src").iterdir()],
    ]:
        assert (
            tf.extractfile("package/" + name).read()
            == (root / "js" / name).read_bytes()
        ), name
with tarfile.open(artifacts / "wlearn_gen-0.1.0.tar.gz") as tf:
    for name, path in [
        *[("csrc/" + p.name, "src/" + p.name) for p in (root / "src").iterdir()],
        *[
            ("wlearn_gen/" + p.name, "py/wlearn_gen/" + p.name)
            for p in (root / "py/wlearn_gen").glob("*.py")
        ],
        ("README.md", "py/README.md"),
    ]:
        assert (
            tf.extractfile("wlearn_gen-0.1.0/" + name).read()
            == (root / path).read_bytes()
        ), name
    assert not any("/tests/" in n or "/temp/" in n for n in tf.getnames())
for path in artifacts.glob("*.whl"):
    with zipfile.ZipFile(path) as z:
        assert not any("/tests/" in n or n.endswith(".pyc") for n in z.namelist())
        for source in (root / "py/wlearn_gen").glob("*.py"):
            assert z.read("wlearn_gen/" + source.name) == source.read_bytes()
for path in (root / "src").iterdir():
    assert (
        path.read_bytes()
        == (root / "js/csrc" / path.name).read_bytes()
        == (root / "py/csrc" / path.name).read_bytes()
    )
hashes = {
    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(artifacts.iterdir())
    if p.suffix in (".tgz", ".gz", ".whl")
}
(artifacts / "SHA256SUMS").write_text(
    "".join(v + "  " + k + "\n" for k, v in hashes.items())
)
(artifacts.parent / "archive-audit.json").write_text(
    json.dumps({"sourceMatches": True, "artifacts": hashes}, indent=2) + "\n"
)
print("Archive contents, canonical C mirrors, JS bundles and Python source match")
