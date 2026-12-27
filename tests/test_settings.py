from __future__ import annotations

import dataclasses

import pytest

from huggingface_mcp.settings import load_settings


def test_defaults() -> None:
    settings = load_settings({})
    assert settings.token == ""
    assert settings.endpoint == "https://huggingface.co"
    assert settings.datasets_server == "https://datasets-server.huggingface.co"
    assert settings.max_items == 100
    assert settings.max_file_bytes == 65536


def test_every_value_is_read() -> None:
    settings = load_settings(
        {
            "HF_TOKEN": "hf_example",
            "HF_ENDPOINT": "https://hub.example.com",
            "HF_DATASETS_SERVER": "https://viewer.example.com",
            "HF_MAX_ITEMS": "7",
            "HF_MAX_FILE_BYTES": "1024",
        }
    )
    assert settings.token == "hf_example"
    assert settings.endpoint == "https://hub.example.com"
    assert settings.datasets_server == "https://viewer.example.com"
    assert settings.max_items == 7
    assert settings.max_file_bytes == 1024


@pytest.mark.parametrize("name", ["HF_ENDPOINT", "HF_DATASETS_SERVER"])
@pytest.mark.parametrize("raw", ["ftp://example.com", "example.com", "https://"])
def test_url_validation(name: str, raw: str) -> None:
    with pytest.raises(RuntimeError, match=name):
        load_settings({name: raw})


@pytest.mark.parametrize("name", ["HF_ENDPOINT", "HF_DATASETS_SERVER"])
def test_url_trailing_slash_is_stripped(name: str) -> None:
    value = "https://example.com/"
    settings = load_settings({name: value})
    loaded = settings.endpoint if name == "HF_ENDPOINT" else settings.datasets_server
    assert loaded == "https://example.com"


def test_http_urls_are_allowed() -> None:
    settings = load_settings({"HF_ENDPOINT": "http://localhost:8080/"})
    assert settings.endpoint == "http://localhost:8080"


@pytest.mark.parametrize("name", ["HF_MAX_ITEMS", "HF_MAX_FILE_BYTES"])
@pytest.mark.parametrize("raw", ["0", "-1", "abc", "1.5"])
def test_integer_validation(name: str, raw: str) -> None:
    with pytest.raises(RuntimeError, match=name):
        load_settings({name: raw})


@pytest.mark.parametrize("name", ["HF_MAX_ITEMS", "HF_MAX_FILE_BYTES"])
def test_integer_values(name: str) -> None:
    settings = load_settings({name: "5"})
    loaded = settings.max_items if name == "HF_MAX_ITEMS" else settings.max_file_bytes
    assert loaded == 5


@pytest.mark.parametrize("name", ["HF_MAX_ITEMS", "HF_MAX_FILE_BYTES"])
def test_blank_integer_falls_back_to_default(name: str) -> None:
    settings = load_settings({name: "  "})
    loaded = settings.max_items if name == "HF_MAX_ITEMS" else settings.max_file_bytes
    assert loaded == (100 if name == "HF_MAX_ITEMS" else 65536)


def test_settings_are_frozen() -> None:
    settings = load_settings({})
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.endpoint = "https://other.example"  # type: ignore[misc]


def test_token_is_not_in_the_repr() -> None:
    settings = load_settings({"HF_TOKEN": "hf_supersecret"})
    assert "supersecret" not in repr(settings)
    assert "token" not in repr(settings)
