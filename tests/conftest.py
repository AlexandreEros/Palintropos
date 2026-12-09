"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _no_user_definitions(tmp_path_factory, monkeypatch):
    """Tests never see the developer's own definition roots: the user data
    directory points at an empty location and TROPOI_PATH is unset."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("xdg-data")))
    monkeypatch.delenv("TROPOI_PATH", raising=False)
