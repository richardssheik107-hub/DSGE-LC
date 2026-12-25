"""Process-local fixture for serial HiGHS LP tests.

Newer SciPy wheels keep a global HiGHS scheduler. A previous solve using
the default thread count can then prevent an explicit one-thread solve
from even starting (HiGHS status 0). Release that scheduler at each module
boundary without changing a single objective, solver option or tolerance.
"""
import unittest


def setUpModule():
    try:
        from scipy.optimize._highspy import _core
    except ImportError:
        # Earlier SciPy builds without this HiGHS binding run as before.
        return
    reset = getattr(_core._Highs, 'resetGlobalScheduler', None)
    if reset is not None:
        reset(True)
        unittest.addModuleCleanup(reset, True)
