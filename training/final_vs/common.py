import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRS = {
    "chasen": "chasen-dp3-entry",
    "kettle": "yakan-dp3",
    "chakin": "chakin-dp3",
    "caddy": "caddy-dp3",
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


config = read(ROOT / "library/tasks/sadocompletev2.7.json")
