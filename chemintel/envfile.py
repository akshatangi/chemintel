"""Tiny .env loader (no extra dependency).
Reads KEY=VALUE lines from a .env file in the repo root (or the current folder).
Real environment variables always win, and empty values are ignored."""
import os

def parse_env(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].strip()
        if k and v:
            out[k] = v
    return out

def load_env(path=None):
    """Load .env into os.environ without overriding variables that are already set. Returns the keys it set."""
    if path is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cands = [os.path.join(root, ".env"), os.path.join(os.getcwd(), ".env")]
    else:
        cands = [path]
    loaded = []
    for p in cands:
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                for k, v in parse_env(f.read()).items():
                    if not os.environ.get(k):
                        os.environ[k] = v
                        loaded.append(k)
    return loaded
