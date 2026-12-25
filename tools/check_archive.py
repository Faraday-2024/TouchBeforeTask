"""Check selected downloaded archives without executing their contents."""
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(args):
    if not args:
        raise SystemExit("Usage: python tools/check_archive.py FILE.zip [FILE.zip ...]")
    lines = (ROOT / "archives" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    hashes = {line[66:]: line[:64] for line in lines}
    for arg in args:
        path = Path(arg).expanduser()
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if hashes.get(path.name) != digest:
            raise SystemExit(f"Unknown filename or digest mismatch: {path.name}")
        with zipfile.ZipFile(path) as archive:
            invalid = archive.testzip()
            if invalid is not None:
                raise SystemExit(f"Invalid member: {invalid}")
        print("OK", path.name, digest)


if __name__ == "__main__":
    main(sys.argv[1:])
