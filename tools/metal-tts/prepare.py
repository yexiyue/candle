"""Prepare an isolated GPU benchmark against a sibling TaleChime checkout."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

tool = Path(__file__).resolve().parent
fork = tool.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination", type=Path)
parser.add_argument("--talechime", type=Path, default=fork.parent / "talechime")
parser.add_argument("--baseline", action="store_true", help="leave model call sites unchanged")
parser.add_argument("--candle", type=Path, default=fork, help="Candle source directory")
parser.add_argument("--vulkan", action="store_true", help="include Vulkan adapter support in the isolated model copies")
args = parser.parse_args()
if args.vulkan and args.baseline:
    parser.error("The original model crates have no Vulkan device selection")
dest = args.destination.resolve()
dest.mkdir(parents=True, exist_ok=False)
model = dest / "talechime"
model.mkdir()
shutil.copyfile(args.talechime / "Cargo.toml", model / "Cargo.toml")
for name in ("voxcpm", "qwen3-tts", "omnivoice"):
    crate = Path("crates") / name
    shutil.copytree(
        args.talechime / crate,
        model / crate,
        ignore=shutil.ignore_patterns("target", ".git"),
    )
    manifest = model / crate / "Cargo.toml"
    package = manifest.read_text()
    if "[package]" not in package or "publish =" in package:
        raise ValueError(f"Review the package metadata for {name}")
    manifest.write_text(package.replace("[package]", "[package]\npublish = false", 1))
if not args.baseline:
    subprocess.run(["git", "apply", str(tool / "models.patch")], cwd=model, check=True)
if args.vulkan:
    subprocess.run(["git", "apply", str(tool / "vulkan.patch")], cwd=model, check=True)
out = dest / "probe"
shutil.copytree(tool / "src", out / "src")
manifest = (tool / "Cargo.toml").read_text().replace("../../../talechime/", "../talechime/")
if args.vulkan:
    manifest = manifest.replace("vulkan = []", 'vulkan = ["candle-core/vulkan", "candle-nn/vulkan"]')
for name in ("candle-core", "candle-nn", "candle-transformers"):
    manifest = manifest.replace(f'"../../{name}"', json.dumps((args.candle.resolve() / name).as_posix(), ensure_ascii=False))
(out / "Cargo.toml").write_text(manifest)
print(out / "Cargo.toml")
