from pathlib import Path

from . import _log, _state


def mount(mountpoint: str, force_remount=False, timeout_ms=120000, readonly=False) -> None:
    # The simulated Drive is a folder in the state directory, linked at the mount point.
    drive = _state() / "drive"
    (drive / "MyDrive").mkdir(parents=True, exist_ok=True)
    point = Path(mountpoint)
    point.parent.mkdir(parents=True, exist_ok=True)
    if not point.exists():
        point.symlink_to(drive)
    _log("drive.mount", mountpoint=str(mountpoint))
