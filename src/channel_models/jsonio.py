import json


def dumps(document: object) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"
