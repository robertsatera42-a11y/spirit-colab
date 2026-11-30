import json

from . import _log, _state


class SecretNotFoundError(Exception):
    pass


class NotebookAccessError(Exception):
    pass


def get(key: str) -> str:
    secrets_file, denied_file = _state() / "secrets.json", _state() / "denied.json"
    secrets = json.loads(secrets_file.read_text()) if secrets_file.exists() else {}
    denied = json.loads(denied_file.read_text()) if denied_file.exists() else []
    _log("userdata.get", key=key)
    if key in denied:
        raise NotebookAccessError(f"Notebook does not have access to secret {key}")
    if key not in secrets:
        raise SecretNotFoundError(f"Secret {key} does not exist.")
    return secrets[key]
