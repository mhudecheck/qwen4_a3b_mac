"""Exercise both packer CLIs with a tiny, deliberately incomplete source file."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(packer):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "input"
        content = b"sample"
        source.write_bytes(content)
        (root / "sub").mkdir()
        symlink = root / "symlink"
        symlink.symlink_to(source)
        hardlink = root / "hardlink"
        os.link(source, hardlink)
        for destination in (source, root / "sub" / ".." / "input", symlink, hardlink):
            result = subprocess.run(
                [packer, source, destination], capture_output=True, text=True, check=False
            )
            assert result.returncode == 1 and "same file" in result.stderr, result
            assert source.read_bytes() == content and os.path.samefile(source, destination)
        for destination in (root / "new", root / "existing"):
            if destination.name == "existing":
                destination.write_bytes(b"previous output")
            result = subprocess.run(
                [packer, source, destination], capture_output=True, text=True, check=False
            )
            assert result.returncode == 1 and "safetensors file too small" in result.stderr, result
        assert not (root / "new").exists()
        assert (root / "existing").read_bytes() == b"previous output"
        assert symlink.is_symlink()
        assert not list(root.glob("*.tmp.*"))


if __name__ == "__main__":
    mtp, dflash, destination_test = sys.argv[1:]
    for binary in (mtp, dflash):
        check(Path(binary).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([Path(destination_test).resolve(), tmp], check=True)
