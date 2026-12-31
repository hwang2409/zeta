"""Limit xdist only for the local test-pr launch, even without conftests."""

import pytest

MAX_WORKERS = 4


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_cmdline_main(config: pytest.Config):
    # This wraps xdist's own cmdline hook, before it expands -n and creates
    # gateways. Work from the parsed options regardless of their origin.
    options = config.option
    if hasattr(options, "maxprocesses"):
        options.maxprocesses = min(options.maxprocesses or MAX_WORKERS, MAX_WORKERS)
        if options.tx:
            options.tx = _limited_tx(options.tx)
    return (yield)


def _limited_tx(specs):
    # xdist's --maxprocesses applies to -n, not explicit --tx gateways.
    limited = []
    remaining = MAX_WORKERS
    for spec in specs:
        prefix, sep, target = spec.partition("*")
        try:
            count = int(prefix) if sep else 1
        except ValueError:
            count = 1
        if count > remaining:
            limited.append(f"{remaining}*{target}")
            break
        limited.append(spec)
        remaining -= max(0, count)
        if not remaining:
            break
    return limited
