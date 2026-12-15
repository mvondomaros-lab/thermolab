"""Readable errors for arithmetic with objects that hold numbers but are none."""

from __future__ import annotations

from ._options import InvalidInput


class NotANumber:
    """Mixin: ``+ - * /`` raise an error that names the attribute to use instead.

    Subclasses set ``_number_hint``, e.g. "use its electronic energy, .energy".
    """

    _number_hint = ""

    def _refuse(self, *_):
        kind = type(self).__name__
        raise InvalidInput(
            f"A {kind} holds several values and is not a number itself; {self._number_hint}"
        )

    __add__ = __radd__ = __sub__ = __rsub__ = _refuse
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __neg__ = _refuse
