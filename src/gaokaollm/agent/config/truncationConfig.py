from dataclasses import dataclass
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from typing import TYPE_CHECKING, Callable, Literal
from collections.abc import Sequence
from langchain_core.language_models import BaseLanguageModel
from langchain_text_splitters import TextSplitter

@dataclass
class TruncationConfig:
    """Configuration for message truncation, used by `langchain_core.messages.trim_messages` to control how messages are shortened."""

    token_counter: Callable[[list[BaseMessage]], int] | Callable[[BaseMessage], int] | BaseLanguageModel
    """Function or llm for counting tokens in a BaseMessage or a list of BaseMessage.
    If a BaseLanguageModel is passed in then BaseLanguageModel.get_num_tokens_from_messages() will be used.
    Set to `len` to count the number of **messages** in the chat history."""

    max_tokens: int
    """Max token count of trimmed messages."""

    strategy: Literal["first", "last"] = "last"
    """Strategy for trimming.
    - "first": Keep the first <= n_count tokens of the messages.
    - "last": Keep the last <= n_count tokens of the messages.
    Default is "last"."""

    allow_partial: bool = False
    """Whether to split a message if only part of the message can be included.
    If ``strategy="last"`` then the last partial contents of a message are included.
    If ``strategy="first"`` then the first partial contents of a message are included.
    Default is False."""

    end_on: str | type[BaseMessage] | Sequence[str | type[BaseMessage]] | None = None
    """The message type to end on. If specified then every message after the last occurrence
    of this type is ignored. If ``strategy=="last"`` then this is done before we attempt
    to get the last ``max_tokens``. If ``strategy=="first"`` then this is done after we
    get the first ``max_tokens``. Can be specified as string names (e.g. "system", "human",
    "ai", ...) or as BaseMessage classes (e.g. SystemMessage, HumanMessage, AIMessage, ...).
    Can be a single type or a list of types. Default is None."""

    start_on: str | type[BaseMessage] | Sequence[str | type[BaseMessage]] | None = None
    """The message type to start on. Should only be specified if ``strategy="last"``.
    If specified then every message before the first occurrence of this type is ignored.
    This is done after we trim the initial messages to the last ``max_tokens``. Does not
    apply to a SystemMessage at index 0 if ``include_system=True``. Can be specified as
    string names (e.g. "system", "human", "ai", ...) or as BaseMessage classes
    (e.g. SystemMessage, HumanMessage, AIMessage, ...). Can be a single type or a list
    of types. Default is None."""

    include_system: bool = False
    """Whether to keep the SystemMessage if there is one at index 0. Should only be
    specified if ``strategy="last"``. Default is False."""

    text_splitter: Callable[[str], list[str]] | TextSplitter | None = None
    """text_splitter: Function or ``langchain_text_splitters.TextSplitter`` for
    splitting the string contents of a message. Only used if
    ``allow_partial=True``. If ``strategy="last"`` then the last split tokens
    from a partial message will be included. if ``strategy=="first"`` then the
    first split tokens from a partial message will be included. Token splitter
    assumes that separators are kept, so that split contents can be directly
    concatenated to recreate the original text. Defaults to splitting on
    newlines."""