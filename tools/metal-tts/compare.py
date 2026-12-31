"""Run two GPU benchmarks in ABBA order or re-analyze their saved PCM."""
import argparse
from array import array
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


def execute(binary, name, weights, folder, repeat, device):
    command = [binary.resolve(), name, weights.resolve(), folder, str(repeat)]
    with folder.with_suffix(".log").open("x") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "TTS_DEVICE": device})


def read(folder, name, order):
    audio = []
    seconds = []
    rates = set()
    rtfs = []
    submits = []
    host_waits = []
    for tag in order:
        path = folder / f"{tag}-{name}"
        log = path.with_suffix(".log").read_text()
        lines = [line for line in log.splitlines() if line.startswith("run=")]
        counters = [line for line in log.splitlines() if line.startswith("dispatch=")]
        if counters and len(counters) != len(lines):
            raise ValueError(f"missing dispatch counters in {path}")
        if name == "vox" and log.splitlines().count("Eos") != len(lines):
            raise ValueError(f"missing end of speech in {path}")
        if len(lines) < 2:
            raise ValueError(f"missing timed runs in {path}")
        for index, line in enumerate(lines):
            row = dict(pair.split("=") for pair in line.split())
            rate = int(row["rate"])
            pcm = array("f", (path / f"{index}.f32").read_bytes())
            if sys.byteorder != "little":
                pcm.byteswap()
            if int(row["run"]) != index or len(pcm) != int(row["samples"]):
                raise ValueError(f"inconsistent samples or run number in {path}")
            if not any(pcm) or not all(map(math.isfinite, pcm)):
                raise ValueError(f"invalid PCM in {path}")
            if index:
                if counters:
                    stats = dict(pair.split("=") for pair in counters[index].split())
                    submits.append(int(stats["submits"]))
                    if "host_waits" in stats:
                        host_waits.append(int(stats["host_waits"]))
                rates.add(rate)
                audio.append(pcm)
                seconds.append(float(row["elapsed"]))
                rtfs.append(seconds[-1] * rate / len(pcm))
    if len(rates) != 1:
        raise ValueError("sample rate changed between runs")
    rate = rates.pop()
    median = statistics.median(seconds)
    rtf = statistics.median(rtfs)
    durations = sorted({len(x) / rate for x in audio})
    stable = all(x == audio[0] for x in audio)
    print(f"{name} {order} audio={durations} seconds={seconds} "
          f"median={median:.6f} RTF={rtf:.6f} repeatable={stable}")
    if any(t <= 0 or not math.isfinite(t) for t in rtfs):
        raise ValueError(f"invalid timing in {name} {order}")
    print(f"RTF range=[{min(rtfs):.6f}, {max(rtfs):.6f}] "
          f"RTF<1={sum(t < 1 for t in rtfs)}/{len(rtfs)}", end="")
    if submits:
        print(f" submits={sorted(set(submits))}", end="")
    print(f" host_waits={sorted(set(host_waits))}" if host_waits else "")
    return median, rtf, rate, audio[-1] if stable else None


def norm(x):
    return math.sqrt(sum(t * t for t in x))


def cosine(a, b):
    return sum(i * j for i, j in zip(a, b)) / (norm(a) * norm(b))


def report(folder, name):
    before, old_rtf, rate, x = read(folder, name, "ad")
    after, new_rtf, new_rate, y = read(folder, name, "bc")
    print(f"elapsed reduction={1-after/before:.2%} throughput gain={old_rtf/new_rtf-1:.2%}")
    if x is None or y is None or len(x) != len(y) or rate != new_rate:
        print("Skipping waveform comparison: varying PCM or mismatched lengths/rates.")
        return
    width = rate // 50

    def envelope(samples):
        return [norm(samples[i:i+width]) for i in range(0, len(samples), width)]

    print(f"identical_pcm={x == y} cosine={cosine(x,y):.9f} relative_l2={norm(a-b for a,b in zip(x,y))/norm(x):.9f} "
          f"envelope_20ms={cosine(envelope(x),envelope(y)):.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binaries", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--weights", nargs=3, type=Path, metavar=("OMNI", "QWEN", "VOX"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--devices", nargs=2, choices=("metal", "cuda", "vulkan"),
                        default=("metal", "metal"))
    args = parser.parse_args()
    if bool(args.binaries) != bool(args.weights) or args.runs < 1:
        parser.error("provide both binaries and weights for a new run, and at least one timed run")
    if args.binaries:
        args.output.mkdir(parents=True, exist_ok=False)
    for idx, model in enumerate(("omni", "qwen", "vox")):
        if args.binaries:
            for tag in "abcd":
                execute(args.binaries[int(tag in "bc")], model, args.weights[idx],
                        args.output / f"{tag}-{model}", args.runs, args.devices[int(tag in "bc")])
        report(args.output, model)
