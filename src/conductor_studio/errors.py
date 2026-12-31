"""What Studio says about each generation failure, and which button it offers.

``core_adapter.py`` decides which ``FailureCode`` a Core error gets. Everything
the user reads or presses for that code is in the table below. No action runs
by itself: a provider request is only ever sent by a click.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .models import FailureCode, FailureInfo, SessionSettings


class ErrorAction(StrEnum):
    """The one next step an error offers; the value is the button label."""

    OPEN_SETTINGS = "Open Settings"
    GENERATE_AGAIN = "Generate again"
    CHANGE_MODEL = "Change model settings"


@dataclass(frozen=True)
class ErrorView:
    message: str
    next_step: str = ""
    action: ErrorAction | None = None
    # Whether the redacted error is in the terminal, so the card can point there.
    logged: bool = False


_ERRORS: dict[FailureCode, ErrorView] = {
    FailureCode.AUTHENTICATION: ErrorView(
        "{provider} rejected the API key, or no key is set.",
        "Add a new key, then generate again.",
        ErrorAction.OPEN_SETTINGS,
    ),
    FailureCode.RATE_LIMIT: ErrorView(
        "{provider} is limiting requests right now.",
        "Wait a moment, then generate again. If it keeps happening, check your "
        "plan and credit.",
        ErrorAction.GENERATE_AGAIN,
    ),
    FailureCode.OUT_OF_CREDIT: ErrorView(
        "Your {provider} account is out of credit or over its spending limit.",
        "Check your API balance and limits with the provider, or switch to another "
        "key, then generate again.",
        ErrorAction.OPEN_SETTINGS,
    ),
    FailureCode.TIMEOUT: ErrorView(
        "{provider} took too long to answer.",
        "Generating again may succeed.",
        ErrorAction.GENERATE_AGAIN,
    ),
    FailureCode.CONNECTION: ErrorView(
        "Studio could not reach {provider}.",
        "Check your internet connection, then generate again.",
        ErrorAction.GENERATE_AGAIN,
    ),
    FailureCode.REQUEST: ErrorView(
        "{provider} could not complete the request.",
        "Generate again, or choose another model.",
        ErrorAction.GENERATE_AGAIN,
    ),
    FailureCode.CONTEXT_LENGTH: ErrorView(
        "The model ran out of context before finishing all variations.",
        "Lower or turn off thinking, choose a model with a larger context, "
        "or set a larger Ollama context window.",
        ErrorAction.CHANGE_MODEL,
    ),
    FailureCode.OUTPUT_LIMIT: ErrorView(
        "The model hit its output token limit before finishing all variations.",
        "Lower or turn off thinking, or choose a model with a larger output limit.",
        ErrorAction.CHANGE_MODEL,
    ),
    FailureCode.NO_TOOL_CALL: ErrorView(
        "The model did not call the MIDI tool, so no variations were returned.",
        "Generating again may succeed.",
        ErrorAction.GENERATE_AGAIN,
    ),
    FailureCode.EMPTY_REPLY: ErrorView(
        "The model sent back an empty reply.",
        "Generate again, or choose another model if it keeps happening.",
        ErrorAction.GENERATE_AGAIN,
    ),
    FailureCode.BAD_RESPONSE: ErrorView(
        "The model's response did not contain the requested number of valid variations.",
        "Generating again may succeed.",
        ErrorAction.GENERATE_AGAIN,
    ),
    # The loops may already be paid for and on disk, so check before paying again.
    FailureCode.SESSION_NOT_SAVED: ErrorView(
        "Studio could not save this session.",
        "Its session folder may still have the loops you were charged for. "
        "Check there, or generate again.",
    ),
}
# Ollama is the one provider with a host setting and no API key.
_OLLAMA_ERRORS: dict[FailureCode, ErrorView] = {
    FailureCode.AUTHENTICATION: ErrorView(
        "Ollama refused access.",
        "Check the host and any sign-in it needs, then generate again.",
        ErrorAction.OPEN_SETTINGS,
    ),
    FailureCode.CONNECTION: ErrorView(
        "Studio could not reach Ollama.",
        "Check that Ollama is running and the host is right, then generate again.",
        ErrorAction.OPEN_SETTINGS,
    ),
}

GENERATION_RUNNING = ErrorView(
    "Another generation is running.",
    "Wait for it to finish, then generate again.",
    ErrorAction.GENERATE_AGAIN,
)
START_FAILED = ErrorView(
    "Generation could not start.",
    "Check the selected model and settings, then generate again.",
    ErrorAction.GENERATE_AGAIN,
    logged=True,
)

SAVE_FAILED = ErrorView(
    "Studio could not save a new session, so nothing was sent.",
    "Check the disk space and permissions of the sessions folder.",
    logged=True,
)
# The provider may already have been paid, so this never offers a new request.
SESSION_LOST = ErrorView(
    "Studio could not show the result of this generation.",
    "Check History before generating again.",
    logged=True,
)


def model_not_ready(message: str | None) -> ErrorView:
    return ErrorView(
        message or "The selected model is not ready.",
        action=ErrorAction.OPEN_SETTINGS,
    )


def _coded(code: FailureCode, provider: str) -> ErrorView:
    if provider == "Ollama" and code in _OLLAMA_ERRORS:
        return _OLLAMA_ERRORS[code]
    return _ERRORS[code]


def failure_message(code: FailureCode, provider: str = "") -> str:
    """Return the full text to save with a failed session.

    Only a provider's own errors name the provider.
    """
    view = _coded(code, provider)
    return f"{view.message.format(provider=provider)} {view.next_step}"


def describe_failure(
    failure: FailureInfo, settings: SessionSettings, *, can_generate: bool
) -> ErrorView:
    """Return what to show for a failed session.

    ``can_generate`` is false for sessions reopened from History, where the
    form may hold different settings than the failed session. Failures saved
    before codes existed show their saved message.
    """
    if failure.code is not None:
        view = _coded(failure.code, settings.provider)
        message = view.message.format(provider=settings.provider)
        next_step, action = view.next_step, view.action
    else:
        # No known cause, so nothing says a new paid request would help.
        message, next_step, action = failure.message, "", None
    if action is ErrorAction.GENERATE_AGAIN and not can_generate:
        action = None
    # A reopened session's log may belong to a terminal that is long closed.
    return ErrorView(message, next_step, action, logged=can_generate)
