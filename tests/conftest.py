"""Shared by every test directory."""
import pytest


@pytest.fixture(autouse=True, scope="session")
def _unpacked_capsules_stay_out_of_the_users_cache(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TROPOI_CACHE_DIR", str(tmp_path_factory.mktemp("trop-cache")))
        yield
