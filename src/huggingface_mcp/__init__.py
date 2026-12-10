"""huggingface-mcp: an MCP server (stdio) for the Hugging Face Hub."""

from __future__ import annotations

from huggingface_mcp._version import __version__

from huggingface_mcp.server import main

__all__ = ["__version__", "main"]
