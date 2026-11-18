"""Verification that unit test suite enforces hermetic offline network isolation."""

import socket

import pytest
from pytest_socket import SocketBlockedError


def test_hermetic_network_socket_is_blocked() -> None:
    """Ensure attempts to open internet network sockets raise SocketBlockedError."""
    with pytest.raises(SocketBlockedError):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect(("1.1.1.1", 80))
