"""Opt-in debug logging for locating Studio and Core bugs.

``conductor-studio --debug`` adds tracebacks to Studio's failure log lines.
Each frame is shown as a path relative to its ``sys.path`` root, such as
``conductor_core/midi.py:88 in build_loop``, so the stack is useful without
printing the install location. Exception text goes through ``diagnostic()``.
"""

from __future__ import annotations

import logging
import os
import sys
import traceback
from types import TracebackType

_ExcInfo = tuple[type[BaseException], BaseException, TracebackType | None]
# Set only by enable_debug_logging(). A DEBUG level set elsewhere (root logger,
# test runner) must not attach tracebacks, because another handler would print
# them raw, with full paths and unredacted error text.
_tracebacks = False


def tracebacks_enabled() -> bool:
    """Whether failure logs attach a traceback (``exc_info``); see ``--debug``."""
    return _tracebacks


def _tail(filename: str) -> str:
    """Return ``filename`` relative to the closest ``sys.path`` root."""
    if filename.startswith("<"):  # <frozen ...>, <string>
        return filename
    path = os.path.abspath(filename)
    candidates = []
    for root in sys.path:
        try:
            relative = os.path.relpath(path, os.path.abspath(root))
        except ValueError:  # a root on another Windows drive
            continue
        if relative != os.pardir and not relative.startswith(os.pardir + os.sep):
            candidates.append(relative)
    # The deepest root gives the module path; outside them, keep the file name.
    best = min(candidates, key=len, default=os.path.basename(path))
    return best.replace(os.sep, "/")


def _frames(error: BaseException) -> list[str]:
    return [
        f"  {_tail(frame.filename)}:{frame.lineno} in {frame.name}"
        for frame in traceback.extract_tb(error.__traceback__)
    ]


class DebugFormatter(logging.Formatter):
    """Format tracebacks as package-relative frames with redacted messages."""

    def formatException(self, ei: _ExcInfo) -> str:
        from .core_adapter import diagnostic  # core_adapter imports this module

        error: BaseException | None = ei[1]
        lines: list[str] = []
        seen: set[int] = set()
        while error is not None and id(error) not in seen:
            seen.add(id(error))
            if lines:  # the record's own message already names the first error
                lines.append(diagnostic(error))
            lines.extend(_frames(error))
            if error.__cause__ is not None:
                error = error.__cause__
                label = "Caused by:"
            elif error.__context__ is not None and not error.__suppress_context__:
                error = error.__context__
                label = "While handling:"
            else:
                break
            lines.append(label)
        return "\n".join(lines)


def enable_debug_logging() -> None:
    """Send Studio's logs, with tracebacks, to stderr at DEBUG level."""
    global _tracebacks
    handler = logging.StreamHandler()
    handler.setFormatter(
        DebugFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger = logging.getLogger("conductor_studio")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    # Records stop here, so a root handler cannot print the raw traceback.
    logger.propagate = False
    _tracebacks = True
