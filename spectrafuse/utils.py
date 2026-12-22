"""Small helpers. `load_yaml` uses PyYAML when installed, otherwise a minimal parser that is
sufficient for the flat / one-level-nested configs shipped in configs/."""
from __future__ import annotations

import json


def _scalar(v: str):
    v = v.split(" #", 1)[0].strip()
    if v in ("", "null", "~", "None"):
        return None
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    if v.startswith("[") or v.startswith("{"):
        return json.loads(v)
    return v.strip("'\"")


def load_yaml_text(text: str) -> dict:
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        pass
    out: dict = {}
    parent = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        k, _, v = line.strip().partition(":")
        if indent == 0:
            if v.split(" #", 1)[0].strip() == "":
                out[k] = {}
                parent = k
            else:
                out[k] = _scalar(v)
                parent = None
        elif parent is not None:
            out[parent][k] = _scalar(v)
    return out


def load_yaml(path: str) -> dict:
    return load_yaml_text(open(path, encoding="utf-8").read())


def parse_value(v: str):
    for cast in (int, float):  # YAML 1.1 reads "1e-3" as a string; numbers must stay numbers
        try:
            return cast(v)
        except ValueError:
            pass
    try:
        import yaml
        return yaml.safe_load(v)
    except ImportError:
        return _scalar(v)
