#!/usr/bin/env python3
"""Capture, refit, and verify a DFlash2 pair for one complete native target."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import collect

HERE = Path(__file__).resolve().parent
CAPTURE = "capture.json"
RECEIPT = "refit.json"
PROFILE = {"target": "--weights", "draft": "--dflash2", "screen": "--draft-screen"}


def revision(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def revisions(paths):
    return {key: revision(path) for key, path in paths.items()}


def sha(path):
    """Stream large checkpoints without mapping another copy into the worker."""
    before = revision(path)
    if not before[2] or not path.is_file():
        raise ValueError(f"Expected a nonempty file at {path}")
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        if sys.platform == "darwin" and before[2] >= 256 << 20:
            fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
        while block := stream.read(2 << 20):
            digest.update(block)
    if before != revision(path):
        raise ValueError(f"File changed while hashing {path}")
    return digest.hexdigest()


def write_once(path, data):
    with path.open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2)
        out.write("\n")


def corpus_digest(root, examples, recorded):
    manifest = root / "manifest.json"
    if json.loads(manifest.read_text()) != examples:
        raise ValueError("Prepared examples differ from the fitting corpus")
    digest = hashlib.sha256()
    digest.update(f"manifest.json {sha(manifest)}\n".encode())
    for suffix in ("ids", "bin"):
        count = len(examples) if recorded or suffix == "ids" else 0
        names = {f"{i}.{suffix}" for i in range(count)}
        if {p.name for p in root.glob(f"*.{suffix}")} != names:
            raise ValueError(f"Unexpected or missing .{suffix} files in {root}")
        for name in sorted(names):
            file = root / name
            if file.is_symlink():
                raise ValueError(f"Tape files must be local regular files: {file}")
            digest.update(f"{name} {sha(file)}\n".encode())
        if suffix == "ids":
            prepared = digest.hexdigest()
    return prepared, digest.hexdigest()


def check_command(command, cwd, paths, recording):
    # macOS ps joins arguments with spaces. Split at flag boundaries to
    # preserve paths containing spaces, and resolve relative to the worker.
    start, *options = re.split(r" (?=--[a-z][a-z0-9-]*(?: |$))", command.strip())
    if not start.endswith(" serve") or (recording and Path(start[:-6]).name != "qwen4_draft_collect"):
        raise ValueError("Expected the native DFlash2 collector" if recording else "Expected a native worker")
    values = {}
    for option in options:
        key, _, value = option.partition(" ")
        if key in values:
            raise ValueError(f"Ambiguous native option {key}")
        values[key] = value
    for name, path in paths.items():
        key = PROFILE[name]
        if not values.get(key) or (cwd / values[key]).resolve() != path.resolve():
            raise ValueError(f"Live worker uses different {name} ({key})")
    if (values.get("--spec") != "dflash2" or values.get("--draft-k") != "7"
            or "--parallel-verify" not in values or float(values.get("--min-draft-confidence", 0)) != 0.45):
        raise ValueError("Expected parallel DFlash2 with seven proposals at confidence 0.45")


def worker(paths, recording):
    """Check the actual engine child of the client endpoint, not an adapter log."""
    def lines(*cmd):
        return subprocess.check_output(cmd, text=True).splitlines()

    listeners = {line[1:] for line in lines("lsof", "-nP", "-iTCP:8080", "-sTCP:LISTEN", "-Fp")
                 if line.startswith("p")}
    if len(listeners) != 1:
        raise ValueError("Expected exactly one listener on port 8080")
    parent = listeners.pop()
    children = [pid for pid, ppid in map(str.split, lines("ps", "-axo", "pid=,ppid=")) if ppid == parent]
    if len(children) != 1:
        raise ValueError("Expected one native worker for the local listener")
    pid = children[0]
    command, = lines("ps", "-ww", "-p", pid, "-o", "command=")
    cwd, = (line[1:] for line in lines("lsof", "-a", "-p", pid, "-d", "cwd", "-Fn") if line.startswith("n"))
    check_command(command, Path(cwd), paths, recording)
    # An atomic path replacement can leave an old checkpoint mapped, even
    # though the worker command names the expected file. Q4DS is read once.
    models = [paths[name].resolve() for name in ("target", "draft")]
    mapped = lines("lsof", "-nP", "-a", "-p", pid, "-Fi", *models)
    if {int(line[1:]) for line in mapped if line.startswith("i")} != {p.stat().st_ino for p in models}:
        raise ValueError("Worker mappings do not match target and draft files")
    return parent, pid


def capture(root, paths):
    examples = collect.corpus()
    if (root / CAPTURE).exists():
        raise FileExistsError(root / CAPTURE)
    prepared, _ = corpus_digest(root, examples, False)
    before = revisions(paths)
    identity = worker(paths, True)
    hashes = {key: sha(path) for key, path in paths.items()}
    print(f"Recording for target SHA-256 {hashes['target']}", flush=True)
    collect.collect(root, examples, 0, len(examples))
    if identity != worker(paths, True) or before != revisions(paths):
        raise ValueError("Worker or model files changed during collection")
    current, tapes = corpus_digest(root, examples, True)
    if prepared != current:
        raise ValueError("Prepared token sequences changed during collection")
    write_once(root / CAPTURE, dict(version=1, inputs=hashes, tapes=tapes))


def check_capture(root, paths):
    path = root / CAPTURE
    digest = sha(path)
    data = json.loads(path.read_text())
    if data.get("version") != 1 or data.get("tapes") != corpus_digest(root, collect.corpus(), True)[1]:
        raise ValueError("Missing or mismatched capture tapes")
    for name, artifact in paths.items():
        if data["inputs"].get(name) != sha(artifact):
            raise ValueError(f"Capture {name} SHA-256 mismatch")
    return digest, data["inputs"]


def fit(root, paths, output, epochs, temperature):
    from pack_draft_biases import pack

    if output.exists():
        raise FileExistsError(output)
    before = revisions(paths)
    capture_sha, inputs = check_capture(root, paths)
    subprocess.run([sys.executable, "-B", HERE / "fit.py", root, "--target", paths["target"],
                    "--draft", paths["draft"], "--output", output, "--epochs", str(epochs),
                    "--teacher-temperature", str(temperature)], check=True)
    offsets = output / f"epoch-{epochs}.npz"
    draft, screen = output / "draft.q4m5", output / "screen.q4ds"
    pack(paths["draft"], paths["screen"], offsets, draft, screen)
    if before != revisions(paths) or capture_sha != check_capture(root, {})[0]:
        raise ValueError("Inputs changed during fitting")
    result = dict(draft=sha(draft), screen=sha(screen))
    if any(result[key] == inputs[key] for key in result):
        raise ValueError("Fitted artifacts must differ from the starting pair")
    write_once(output / RECEIPT, dict(version=1, capture=capture_sha, target=inputs["target"],
                                      epoch=epochs, temperature=temperature, offsets=sha(offsets), fitted=result))


def verify(root, paths, output, live):
    before = revisions(paths)
    data = json.loads((output / RECEIPT).read_text())
    if data.get("version") != 1 or type(data.get("epoch")) is not int or data["epoch"] < 1:
        raise ValueError("Expected a completed target-bound refit")
    capture_sha, inputs = check_capture(root, {"target": paths["target"]})
    if data["capture"] != capture_sha or data["target"] != inputs["target"]:
        raise ValueError("Refit belongs to another target or collection")
    if data["offsets"] != sha(output / f"epoch-{data['epoch']}.npz"):
        raise ValueError("Fitted offsets SHA-256 mismatch")
    for name in ("draft", "screen"):
        if data["fitted"][name] == inputs[name] or data["fitted"][name] != sha(paths[name]):
            raise ValueError(f"Fitted {name} SHA-256 mismatch")
    if live:
        worker(paths, False)
    if before != revisions(paths):
        raise ValueError("Worker files changed during verification")
    print(json.dumps(dict(target=inputs["target"], fitted=data["fitted"], live=live), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("collect", "fit", "verify"):
        action = actions.add_parser(name)
        action.add_argument("directory", type=Path)
        for flag in PROFILE:
            action.add_argument("--" + flag, type=Path, required=True)
        if name != "collect":
            action.add_argument("--output", type=Path, required=True)
        if name == "fit":
            action.add_argument("--epochs", type=int, default=1, help="merge the final epoch")
            action.add_argument("--teacher-temperature", type=float, default=1.0)
        if name == "verify":
            action.add_argument("--live", action="store_true", help="also require the listener to use this pair")
    args = parser.parse_args()
    paths = {key: getattr(args, key) for key in PROFILE}
    try:
        if args.action == "collect":
            capture(args.directory, paths)
        elif args.action == "fit":
            fit(args.directory, paths, args.output, args.epochs, args.teacher_temperature)
        else:
            verify(args.directory, paths, args.output, args.live)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
