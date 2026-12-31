"""Open descriptor-owning file contexts without blocking the runtime loop."""

from contextlib import AbstractContextManager, asynccontextmanager

from ...core.thread_call import run_must_complete_thread_call, run_owned_thread_call


@asynccontextmanager
async def open_off_loop[T](context: AbstractContextManager[T]):
    def close(_value: T) -> None:
        context.__exit__(None, None, None)

    value = await run_owned_thread_call(context.__enter__, close, close_is_thread_safe=True)
    try:
        yield value
    finally:
        await run_must_complete_thread_call(lambda: close(value))
