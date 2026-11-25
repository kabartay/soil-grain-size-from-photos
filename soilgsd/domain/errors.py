"""Exception hierarchy of the package.

Every error raised on purpose by ``soilgsd`` derives from :class:`SoilGsdError`, so the command-line interface can
report it as a one-line message and a non-zero exit code, while genuine bugs still surface as tracebacks.

- :class:`DataError`: an input file is missing, unreadable or does not have the expected content.
- :class:`ConfigurationError`: an option, parameter or argument is invalid.
- :class:`NotFittedError`: a model was asked to predict before it was fitted.
"""

from __future__ import annotations


class SoilGsdError(Exception):
    """Base class of every deliberate ``soilgsd`` error."""


class DataError(SoilGsdError):
    """An input (competition file, photo, cache, run file) is missing, unreadable or malformed."""


class ConfigurationError(SoilGsdError, ValueError):
    """An option or parameter is invalid; also a :class:`ValueError` for callers that catch that."""


class NotFittedError(SoilGsdError, RuntimeError):
    """A model's ``predict`` was called before ``fit``."""
