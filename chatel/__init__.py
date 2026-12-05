"""ChatEL: Olvasó, the reflecting self of endolexis, in a chat whose outside world is text."""
from .textsense import word_events, message_features
from .self12 import DIMS, Self12
from .reader import Reader

__version__ = "0.1.0"
__all__ = ["word_events", "message_features", "DIMS", "Self12", "Reader", "__version__"]
