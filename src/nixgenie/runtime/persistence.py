import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


@contextmanager
def checkpoints(path: Path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Reject symlinks and unsafe permissions instead of silently opening them.
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if os.fstat(fd).st_mode & 0o077:
            raise PermissionError("Checkpoint file must be private")
    finally:
        os.close(fd)
    with sqlite3.connect(path, check_same_thread=False) as connection:
        try:
            yield SqliteSaver(connection)
        finally:
            connection.close()
