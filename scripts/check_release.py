"""Check the Git index and reachable history before publishing a release."""

import re
import subprocess
import sys

MAX_BYTES = 50_000_000
RULES = {
    "private key": rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----",
    "GitHub credential": rb"\b(?:gh[pousr]_[A-Za-z0-9]{32,255}|github_pat_[A-Za-z0-9_]{40,255})\b",
    "AWS access key": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "provider token": rb"\b(?:xox[baprs]-[A-Za-z0-9-]{20,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{25,}|AIza[A-Za-z0-9_-]{35})\b",
    "credential in URL": rb"https?://[^ \r\n/@:]{2,}:[^ \r\n/@]{4,}@[^ \r\n/]+",
    "credential assignment": rb"""(?im)^\s*(?:export\s+)?(?:[A-Z_]*(?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|CLIENT_SECRET|PASSWORD))\s*[:=]\s*["']?(?!your[-_]|example|placeholder|changeme|dummy|[<$%])[\w./+=-]{12,}""",
}


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    index = {}
    for line in git("ls-files", "--stage", "-z").split(b"\x00"):
        if line:
            details, path = line.split(b"\t", 1)
            _, oid, _ = details.split()
            index[oid] = path
    objects = {}
    for entry in git("rev-list", "--objects", "--all").splitlines():
        oid, _, path = entry.partition(b" ")
        objects[oid] = path
    objects.update(index)

    findings = []
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as batch:
        for oid, path in objects.items():
            batch.stdin.write(oid + b"\n")
            batch.stdin.flush()
            _, kind, raw_size = batch.stdout.readline().split()
            size = int(raw_size)
            payload = batch.stdout.read(size)
            batch.stdout.read(1)
            if kind != b"blob":
                continue
            filename = path.decode("utf-8", errors="replace")
            basename = filename.rsplit("/", 1)[-1].lower()
            if size > MAX_BYTES:
                findings.append(f"size {size:,} bytes: {filename}")
            if ((basename == ".env" or basename.startswith(".env.")) and basename != ".env.example"
                    or basename in {".netrc", "credentials.json", "id_rsa", "id_ed25519"}):
                findings.append(f"credential filename: {filename}")
            if b"\x00" not in payload[:4096]:
                for label, rule in RULES.items():
                    if re.search(rule, payload) and filename != "scripts/check_release.py":
                        findings.append(f"{label}: {filename}")
        batch.stdin.close()
        if batch.wait():
            raise RuntimeError("Could not inspect Git objects")
    if findings:
        print("\n".join(sorted(set(findings))))
        return 1
    print(f"Checked {len(objects)} Git objects from the index and reachable history.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
