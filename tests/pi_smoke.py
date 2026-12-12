"""Run the local Pi client against a running native Kitani server. No model tools."""

import argparse
import subprocess
import tempfile

DIRECT = "Follow the user's output format exactly. Return the final answer alone, without commentary, Markdown wrappers or repeated text. When compact JSON is requested, omit whitespace."
CASES = (
    ("Respond with just the text PI_READY", "PI_READY"),
    ("Compute 19 times 17. Return only the integer.", "323"),
    ("Return the first four positive odd numbers as a compact JSON array with no spaces.", "[1,3,5,7]"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="Use a fixed system prompt to isolate the model from directory-specific context")
    args = parser.parse_args()
    command = [
        "pi", "--no-session", "--no-tools", "--no-skills", "--no-extensions",
        "--provider", "local-qwen4", "--model", "qwen4-35b-a3b-kitani-uncensored", "--thinking", "off",
    ]
    if args.direct:
        command.extend(["--system-prompt", DIRECT])

    failures = 0
    with tempfile.TemporaryDirectory(prefix="qwen-pi-") as cwd:
        for prompt, expected in CASES:
            result = subprocess.run([*command, "-p", prompt], cwd=cwd, capture_output=True, text=True, timeout=90)
            result.check_returncode()
            actual = result.stdout.strip()
            if actual != expected:
                failures += 1
                print(f"FAIL expected {expected!r}, received {len(actual)} characters")
            else:
                print(f"PASS {expected!r}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
