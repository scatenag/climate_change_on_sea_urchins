"""Whether the files a workflow step is about to publish hold the Copernicus credentials. Used by the workflows that download
with the repository's secrets: a step publishes only what this check has passed. When no file holds a credential it writes
`publish=true` to the step's outputs, and the upload of the artifact is conditional on it, so that a step that stops before the
check publishes nothing.

Looked for, as bytes, in the name and in the content of every file: each credential as it is (and without surrounding blanks),
quoted (repr, JSON with and without escaped non-ASCII) and URL-encoded (upper- and lower-case hexadecimal). Other encodings,
base64 among them, are not looked for. A symbolic link is refused: what the upload would follow is not checked. Both
credentials are needed: without them there is nothing to look for, and nothing is allowed.

usage, in a step that has the secrets in its environment: publish_check.py <folder> [<folder> ...]
exit 0: checked (or no folder exists, and nothing is allowed); exit 2: a credential or a link was found, an argument is not a
folder, or the environment does not hold both credentials."""
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import quote, quote_plus

VARIABLES = ("COPERNICUSMARINE_SERVICE_USERNAME", "COPERNICUSMARINE_SERVICE_PASSWORD")


def holds_credential(content: bytes, secrets) -> bool:
    forms = set()
    for secret in secrets:
        for s in {secret, secret.strip()}:
            encoded = {quote(s), quote(s, safe=""), quote_plus(s)}
            lower = {re.sub("%[0-9A-F]{2}", lambda m: m.group().lower(), e) for e in encoded}
            forms.update({s, repr(s)[1:-1], json.dumps(s)[1:-1], json.dumps(s, ensure_ascii=False)[1:-1]}, encoded, lower)
    return any(form.encode(errors="surrogateescape") in content for form in forms if form)


def credential_file(folder: Path, secrets) -> str | None:
    """The first thing under `folder` that keeps it from being published -- a file whose name or content holds a credential, or a
    link -- described without repeating a name that holds one."""
    if folder.is_symlink():
        return f"{folder.name}, which is a link"
    for f in sorted(folder.rglob("*")):
        name = str(f.relative_to(folder))
        if holds_credential(name.encode(errors="surrogateescape"), secrets):
            return f"a file under {folder.name} whose name holds it"
        if f.is_symlink():
            return f"{folder.name}/{name}, which is a link"
        if f.is_file() and holds_credential(f.read_bytes(), secrets):
            return f"{folder.name}/{name}"
    return None


def allow_publication(folders, secrets) -> bool:
    """Check the folders for the two credentials; if none holds them, tell the workflow step that they can be published."""
    secrets = list(secrets)
    if len(secrets) != 2 or not all(s and s.strip() for s in secrets):
        print("FAIL: both credentials are needed to look for them: nothing is published", file=sys.stderr)
        return False
    for folder in folders:
        found = credential_file(Path(folder), secrets)
        if found:
            print(f"FAIL: credentials found in, or a link at, {found}", file=sys.stderr)
            return False
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("publish=true\n")
    return True


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: publish_check.py <folder> [<folder> ...]", file=sys.stderr)
        return 2
    if any(Path(a).exists() and not Path(a).is_dir() for a in argv):
        print("FAIL: an argument is not a folder: nothing is published", file=sys.stderr)
        return 2
    secrets = [os.environ.get(v) for v in VARIABLES]
    if not all(secrets):
        print("FAIL: both credentials are needed to look for them: nothing is published", file=sys.stderr)
        return 2
    folders = [Path(a) for a in argv if Path(a).is_dir()]
    if not folders:
        print("nothing to publish: no such folder")
        return 0
    return 0 if allow_publication(folders, secrets) else 2


if __name__ == "__main__":
    raise SystemExit(main())
