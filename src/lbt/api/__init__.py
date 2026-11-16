"""FastAPI REST API.

The application lives in :mod:`lbt.api.app`. This package intentionally does
not import it eagerly: ``lbt.jobs`` imports the API schemas, and an eager
``from lbt.api.app import app`` here would make ``import lbt.jobs`` fail with a
partially initialised module (app -> routes -> jobs -> schemas -> package).
"""

from __future__ import annotations

__all__: list[str] = []
