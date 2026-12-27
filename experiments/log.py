"""Save experiment results as they finish, so a stopped run can carry on."""

import json

from arena import HERE

FOLDER = HERE / "results" / "experiments"


def load(name):
    path = FOLDER / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def save(name, key, value):
    FOLDER.mkdir(parents=True, exist_ok=True)
    everything = load(name)
    everything[key] = value
    (FOLDER / f"{name}.json").write_text(json.dumps(everything, indent=1))
