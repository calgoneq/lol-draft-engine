import socket

import pytest

from src.common import config


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    """Tests neither consume private credentials nor perform network requests."""
    for name in ('RIOT_API_KEY', 'RIOT_PLATFORM', 'RIOT_ROUTING', 'LOL_PATH'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, 'PROJECT_ROOT', tmp_path)

    def deny_network(*args, **kwargs):
        raise AssertionError('Unit tests must not access the network; use a fixed fixture or MockTransport')

    monkeypatch.setattr(socket.socket, 'connect', deny_network)
    monkeypatch.setattr(socket.socket, 'connect_ex', deny_network)
