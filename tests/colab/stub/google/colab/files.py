import shutil

from . import _log, _state


def download(filename: str) -> None:
    target = _state() / "downloads"
    target.mkdir(exist_ok=True)
    shutil.copy2(filename, target)
    _log("files.download", filename=str(filename))
