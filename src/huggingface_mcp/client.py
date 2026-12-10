"""The only place huggingface-mcp talks to the Hugging Face Hub.

``huggingface_hub`` is imported here and nowhere else. The handle bundles the
Hub API, the Hub filesystem and the HTTP session used for the dataset viewer,
together with the validated settings that govern every call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from huggingface_hub import HfApi, HfFileSystem
from huggingface_hub.utils import get_session

if TYPE_CHECKING:
    from huggingface_mcp.server import Settings


@dataclass(frozen=True)
class ClientHandle:
    """Injected Hub clients plus the settings that govern every tool call."""

    api: Any = field(repr=False)
    fs: Any = field(repr=False)
    http: Any = field(repr=False)
    settings: Settings


def create_client(settings: Settings) -> ClientHandle:
    """Build the production Hub clients from validated settings.

    ``token=False`` disables huggingface_hub's implicit pickup of a token saved
    by ``hf auth login``: access is anonymous unless HF_TOKEN is set.
    """
    token = settings.token or False
    return ClientHandle(
        api=HfApi(token=token, endpoint=settings.endpoint),
        fs=HfFileSystem(token=token, endpoint=settings.endpoint),
        http=get_session(),
        settings=settings,
    )
