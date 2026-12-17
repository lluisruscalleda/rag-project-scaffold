"""Provision a dedicated local key without printing it or using a shared DB user."""

import argparse
import hashlib
import os
import re
import secrets
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api_root", type=Path)
    args = parser.parse_args()
    server = args.api_root / ".env"
    client = Path(__file__).resolve().parents[1] / ".env.local"
    config = server.read_text()
    if re.search(r"^[ \t]*RAG_READ_KEY_SHA256[ \t]*=[ \t]*\S+", config, re.MULTILINE):
        raise SystemExit("An API digest already exists. Refusing to replace it.")
    key = secrets.token_hex(32)
    digest = hashlib.sha256(key.encode()).hexdigest()
    updated = re.sub(r"^RAG_READ_KEY_SHA256=[ \t]*$", "", config, flags=re.MULTILINE)
    with os.fdopen(os.open(client, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        out.write(f"REFUSONLINE_API_KEY={key}\n")
    server.write_text(updated.rstrip("\n") + f"\nRAG_READ_KEY_SHA256={digest}\n")


if __name__ == "__main__":
    main()
