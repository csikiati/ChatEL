"""The tests run without the NRC lexicon (not bundled): they choose the built-in word list on purpose."""
import pytest

from chatel import meaning


@pytest.fixture(autouse=True)
def builtin_lexicon():
    old = meaning.use("builtin")
    yield
    meaning.use(old)
