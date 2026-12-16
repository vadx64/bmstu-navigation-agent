from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic


MODEL_TIME_LIMIT = 30.0
_DEADLINE: ContextVar[float | None] = ContextVar("model_deadline", default=None)
_WORKERS = ThreadPoolExecutor(max_workers=8, thread_name_prefix="openrouter")


class ModelRequestError(RuntimeError):
    """The provider could not complete the request."""


@contextmanager
def model_budget() -> Iterator[None]:
    token = _DEADLINE.set(monotonic() + MODEL_TIME_LIMIT)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def remaining_seconds() -> float:
    deadline = _DEADLINE.get()
    remaining = MODEL_TIME_LIMIT if deadline is None else deadline - monotonic()
    if remaining <= 0:
        raise ModelRequestError("Истекло время ожидания модели.")
    return remaining


def call_model[T](operation: Callable[[], T]) -> T:
    # The transport timeout can restart while a response is being read.
    timeout = remaining_seconds()
    future = _WORKERS.submit(operation)
    try:
        return future.result(timeout=timeout)
    except TimeoutError as error:
        future.cancel()
        raise ModelRequestError("Истекло время ожидания модели.") from error
