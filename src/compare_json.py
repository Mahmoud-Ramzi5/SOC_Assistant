"""Compare JSON files while ignoring nondeterministic generated timestamps."""
from __future__ import annotations

import json
import sys
from pathlib import Path

IGNORED_PATHS = {"provenance.generated_at_utc", "generated_at_utc"}


def _drop_ignored(value, path=""):
    if isinstance(value, dict):
        return {
            key: _drop_ignored(item, f"{path}.{key}" if path else key)
            for key, item in value.items()
            if (f"{path}.{key}" if path else key) not in IGNORED_PATHS
        }
    if isinstance(value, list):
        return [_drop_ignored(item, f"{path}[{index}]") for index, item in enumerate(value)]
    return value


def _diff(old, new, path=""):
    differences = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            child = f"{path}.{key}" if path else key
            if key not in old or key not in new:
                differences.append({"path": child, "old": old.get(key), "new": new.get(key)})
            else:
                differences.extend(_diff(old[key], new[key], child))
    elif isinstance(old, list) and isinstance(new, list):
        for index in range(max(len(old), len(new))):
            child = f"{path}[{index}]"
            if index >= len(old) or index >= len(new):
                differences.append({"path": child, "old": old[index] if index < len(old) else None, "new": new[index] if index < len(new) else None})
            else:
                differences.extend(_diff(old[index], new[index], child))
    elif old != new:
        differences.append({"path": path, "old": old, "new": new})
    return differences


def compare_json(new_path: str, old_path: str):
    new = _drop_ignored(json.loads(Path(new_path).read_text()))
    old = _drop_ignored(json.loads(Path(old_path).read_text()))
    return _diff(old, new)


if __name__ == "__main__":
    differences = compare_json(sys.argv[1], sys.argv[2])
    if differences:
        print(json.dumps(differences, indent=2))
        raise SystemExit(1)
