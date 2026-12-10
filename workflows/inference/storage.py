"""Keep large archives on a chosen volume without replacing existing paths."""

from pathlib import Path


def link_archive(local, destination):
    local, destination = Path(local), Path(destination)
    if local.is_symlink():
        if local.resolve() != destination.resolve():
            raise ValueError(f"Existing archive link points elsewhere: {local}")
    elif local.exists():
        raise FileExistsError(
            f"Expected an archive symlink, found a local path: {local}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.is_symlink():
        local.symlink_to(destination, target_is_directory=True)
    return local
