"""Readable errors for misspelled options of the student-facing functions."""

from __future__ import annotations

import difflib
import functools
import inspect


class InputError(Exception):
    """A wrong input whose message says what to change.

    In a notebook, these errors are shown without the frames inside ThermoLab.
    """


class InvalidInput(InputError, TypeError):
    pass


class InvalidSmiles(InputError, ValueError):
    pass


class InvalidValue(InputError, ValueError):
    """A value of the right kind that cannot be meant, e.g. a barrier in the wrong unit."""


# Names a student may plausibly try for an option, mapped to its real name.
ALIASES = {
    "σ": "sigma",
    "symmetry_number": "sigma",
    "symmetry": "sigma",
    "temperature": "T",
    "pressure": "p",
    "model": "vib",
    "vibration": "vib",
    "ν0": "cutoff",
    "nu0": "cutoff",
    "nu_0": "cutoff",
}


def suggestion(name: str, valid) -> str | None:
    """The valid name closest to ``name``: same letters in other case, alias, or similar."""
    valid = list(valid)
    for candidate in valid:
        if candidate.lower() == name.lower():
            return candidate
    if ALIASES.get(name) in valid:
        return ALIASES[name]
    close = difflib.get_close_matches(name, valid, n=1, cutoff=0.6)
    return close[0] if close else None


def _plain_signature(function) -> inspect.Signature:
    """The signature without type annotations, as ``?`` shows it to students."""
    signature = inspect.signature(function)
    parameters = [
        p.replace(annotation=inspect.Parameter.empty) for p in signature.parameters.values()
    ]
    return signature.replace(parameters=parameters, return_annotation=inspect.Signature.empty)


def checked(label: str, *, also=(), example: str = "T=500"):
    """Decorator: unknown keyword options raise a TypeError that names the valid ones.

    ``label`` is the name students write (``tl.thermochemistry``); ``also`` lists
    options that are passed on through ``**options``.
    """

    def decorate(function):
        signature = inspect.signature(function)
        kinds = inspect.Parameter
        names = [
            p.name
            for p in signature.parameters.values()
            if p.kind in (kinds.POSITIONAL_OR_KEYWORD, kinds.KEYWORD_ONLY)
        ]
        positional = [
            p.name
            for p in signature.parameters.values()
            if p.kind in (kinds.POSITIONAL_ONLY, kinds.POSITIONAL_OR_KEYWORD)
        ]
        any_positional = any(p.kind is kinds.VAR_POSITIONAL for p in signature.parameters.values())
        valid = [*names, *also]
        # shown in messages: without the leading values if the others are keyword-only
        keyword_only = [
            p.name for p in signature.parameters.values() if p.kind is kinds.KEYWORD_ONLY
        ]
        shown = ", ".join([*keyword_only, *also] if keyword_only else valid)

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if not any_positional and len(args) > len(positional):
                count = "one value" if len(positional) == 1 else f"{len(positional)} values"
                raise InvalidInput(
                    f"{label} takes {count} without a name ({', '.join(positional)}). "
                    f"Write the others with their name, for example {label}(..., {example}). "
                    f"The options are: {shown} (see {label}?)."
                )
            for key in kwargs:
                if key not in valid:
                    close = suggestion(key, valid)
                    hint = f" Did you mean {close}?" if close else ""
                    raise InvalidInput(
                        f"{label} has no option '{key}'.{hint} "
                        f"The options are: {shown} (see {label}?)."
                    )
            return function(*args, **kwargs)

        wrapper.__signature__ = _plain_signature(function)
        return wrapper

    return decorate
