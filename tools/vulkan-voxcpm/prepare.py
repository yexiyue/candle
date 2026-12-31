"""Prepare the isolated VoxCPM2 experiment without editing either checkout."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

probe = Path(__file__).resolve().parent
fork = probe.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination", type=Path, help="new directory for the probe")
parser.add_argument("--talechime", type=Path, default=fork.parent / "talechime")
args = parser.parse_args()
dest = args.destination.resolve()
dest.mkdir(parents=True, exist_ok=False)
# Preserve inherited package metadata and workspace dependencies.
model = dest / "talechime"
model.mkdir()
shutil.copyfile(args.talechime / "Cargo.toml", model / "Cargo.toml")
crate = Path("crates/voxcpm")
shutil.copytree(args.talechime / crate, model / crate, ignore=shutil.ignore_patterns("target", ".git"))
manifest = model / crate / "Cargo.toml"
package = manifest.read_text(encoding="utf-8")
if "[package]" not in package or "publish =" in package:
    raise ValueError("Review the VoxCPM package metadata")
manifest.write_text(package.replace("[package]", "[package]\npublish = false", 1), encoding="utf-8")
subprocess.run(
    ["git", "apply", str(probe / "sdpa.patch"), str(probe / "locdit.patch")],
    cwd=model,
    check=True,
)

out = dest / "probe"
shutil.copytree(probe / "src", out / "src")
manifest = (probe / "Cargo.toml").read_text(encoding="utf-8")
manifest = manifest.replace("../../../talechime/", "../talechime/")
for name in ("candle-core", "candle-nn"):
    manifest = manifest.replace(f'"../../{name}"', json.dumps((fork / name).as_posix(), ensure_ascii=False))
(out / "Cargo.toml").write_text(manifest, encoding="utf-8")
print(out / "Cargo.toml")
