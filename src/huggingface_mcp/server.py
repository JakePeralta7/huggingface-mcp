"""huggingface-mcp entrypoint: wiring and stdio startup.

Settings live in ``settings.py`` and are read from the environment exactly
once by ``load_settings``; helper modules never touch ``os.environ``.
"""

from __future__ import annotations

import logging
import sys

from huggingface_mcp import __version__, runtime
from huggingface_mcp.client import create_client

# Importing the helper modules registers their tools on the shared MCP server.
from huggingface_mcp.helpers import collections as _collections  # noqa: F401
from huggingface_mcp.helpers import datasets as _datasets  # noqa: F401
from huggingface_mcp.helpers import files as _files  # noqa: F401
from huggingface_mcp.helpers import models as _models  # noqa: F401
from huggingface_mcp.helpers import repos as _repos  # noqa: F401
from huggingface_mcp.helpers import spaces as _spaces  # noqa: F401
from huggingface_mcp.helpers import users as _users  # noqa: F401
from huggingface_mcp.helpers import viewer as _viewer  # noqa: F401
from huggingface_mcp.settings import load_settings

logger = logging.getLogger(__name__)


class _CorrelationFilter(logging.Filter):
    """Give records from third-party libraries a correlation ID."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "correlation_id"):
            record.correlation_id = runtime.get_correlation_id() or "init"
        return True


def main() -> None:
    """Wire the client and run the stdio MCP server."""
    settings = load_settings()

    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(_CorrelationFilter())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s [%(correlation_id)s] %(message)s",
        handlers=[handler],
    )

    runtime.set_client(create_client(settings))
    logger.info(
        "server_start",
        extra={"correlation_id": "init", "version": __version__},
    )
    runtime.mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
