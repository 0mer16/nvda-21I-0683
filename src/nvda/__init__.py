"""NVDA market intelligence service."""
import sys

__version__ = "1.0.0"

# Never let console encoding crash the service: third-party libraries (e.g. MLflow) print emoji, which a
# non-UTF-8 console (Windows cp1252) cannot encode. Unencodable characters are escaped instead of raising.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):  # pragma: no cover - non-standard streams
        pass
