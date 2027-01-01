"""pytest plugin for the AMD Windows runner: ends the process hard after its last result. There HIP can hold a process for ever that has streamed a model (R33e), and a finished run then waited for its time limit. The report file and the summary are written before this."""
import atexit, os, sys
import pytest
STATUS = [None]


def _end(status):
    if sys.platform != "win32": os._exit(status)
    import ctypes
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.TerminateProcess(k.GetCurrentProcess(), status)


def _leave():
    if STATUS[0] is None: return  # no result was written: leave as before
    for f in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        try: f.flush()
        except Exception: pass
    _end(STATUS[0])


def pytest_configure(config): atexit.register(_leave)  # early, so that it runs after what the tests register


@pytest.hookimpl(trylast = True)
def pytest_sessionfinish(session, exitstatus): STATUS[0] = int(exitstatus)
