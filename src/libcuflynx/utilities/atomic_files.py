"""Replacing a file that readers may have open."""
import os
import time

#: seconds ``replace`` keeps retrying a refused rename before it raises
REPLACE_TIMEOUT = 2.0


def replace(src, dst, timeout=REPLACE_TIMEOUT):
    """``os.replace(src, dst)``, retried while it raises ``PermissionError``.

    Windows refuses to rename over a file another process has open (a reader, an antivirus or
    indexing scan), with ``PermissionError`` [WinError 5]; the open is usually brief. Retries
    with a growing pause for up to ``timeout`` seconds, then raises the last error."""
    deadline = time.monotonic() + timeout
    pause = 0.01
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(pause)
            pause = min(pause * 2, 0.2)
