"""Temporary timing hooks for the ZETA-70 measurement branch only."""

import json
import os
from pathlib import Path
from time import monotonic_ns

import pytest


def pytest_configure(config):
    worker = getattr(config, "workerinput", {}).get("workerid", "controller")
    recorder = Recorder(Path(os.environ["ZETA_CI_MEASURE_DIR"]) / f"{worker}.jsonl")
    config.pluginmanager.register(recorder)
    config.add_cleanup(recorder.stream.close)


class Recorder:
    def __init__(self, path):
        self.stream = path.open("w", encoding="utf-8", buffering=1)
        self.phases = []

    def record(self, event, **data):
        self.stream.write(json.dumps(dict(event=event, **data)) + "\n")

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_sessionstart(self, session):
        self.record("session_start", at_ns=monotonic_ns())
        return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_collection(self, session):
        start = monotonic_ns()
        result = yield
        self.record("collection", start_ns=start, end_ns=monotonic_ns(), count=len(session.items))
        return result

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item):
        self.phases = []
        start = monotonic_ns()
        result = yield
        self.record("test", nodeid=item.nodeid, start_ns=start, end_ns=monotonic_ns(), phases=self.phases)
        return result

    def pytest_runtest_logreport(self, report):
        if not hasattr(report, "worker_id"):
            self.phases.append(dict(phase=report.when, outcome=report.outcome,
                                    duration_s=report.duration, xfail=hasattr(report, "wasxfail")))

    def pytest_sessionfinish(self, session, exitstatus):
        self.record("session_finish", at_ns=monotonic_ns(), exitstatus=int(exitstatus))
