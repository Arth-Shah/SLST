import os, sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.fake_data import make_fake_dataset  # noqa: E402


@pytest.fixture(scope="session")
def fake_root(tmp_path_factory):
    return make_fake_dataset(str(tmp_path_factory.mktemp("fake_mlaad")))
