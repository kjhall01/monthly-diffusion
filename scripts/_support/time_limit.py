"""Walltime or scheduler signal: exit 75 and replay the last partial epoch."""

import signal
from time import perf_counter

_interrupted = False


def _request_stop(signum, frame):
    global _interrupted
    _interrupted = True


for _signal in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
    signal.signal(_signal, _request_stop)


class TrainingTimeLimit(Exception):
    pass


def check_time_limit(deadline):
    if _interrupted or perf_counter() >= deadline:
        raise TrainingTimeLimit()
