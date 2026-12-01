"""CPU checks for MpiMath + help_funcs.safe_math. No GPU. Run with the engine's python:

    G:/ComfyUi/python_embeded/python.exe tests/test_safe_math.py

help_funcs imports comfy/folder_paths: set COMFYUI_DIR, default G:/ComfyUi/ComfyUI.
A refused expression used to come back as a silent 0.0 (Cubric Studio MPI-1704: `max()` floored every LTX 2.5
Extend clip to /64); it now fails the run. An arithmetic error on some inputs keeps its 0.0 (Cubric Studio MPI-1714).
"""
import importlib
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))

# Load math.py as a submodule without running the pack's __init__ (it imports every node).
pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
help_funcs = importlib.import_module("mpinodes.help_funcs")
MpiMath = importlib.import_module("mpinodes.math").MpiMath
safe_math, RefusedExpression = help_funcs.safe_math, help_funcs.RefusedExpression


def node(expr, a=0, b=0, c=0):
    return MpiMath().doit(a, expr, b, c)[0]


def raises(expr, **kw):
    try:
        node(expr, **kw)
    except ValueError as e:
        return str(e)
    return None


# What graphs already use, unchanged
assert node("floor(a/64+0.5)*64", a=1080) == 1088
assert node("a if a > 5 else 5", a=2) == 5
assert node("(floor(a/64+0.5) if floor(a/64+0.5) > 1 else 1)*64", a=40) == 64
assert node("False if c else a*b <= 1", a=1, b=1, c=0) is True
assert node("12") == 12

# The four builtins now run
assert node("max(floor(a/64+0.5),1)*64", a=1080) == 1088
assert node("max(floor(a/64+0.5),1)*64", a=20) == 64
assert node("min(a, b)", a=3, b=7) == 3
assert node("abs(a - b)", a=3, b=7) == 4
assert node("round(a / 3, 2)", a=10) == 3.33

# Arithmetic errors on some inputs keep their old 0.0
assert node("a / b", a=1, b=0) == 0.0
assert node("sqrt(a)", a=-1) == 0.0
assert node("max(a)", a=5) == 0.0  # max of one number: a TypeError, not a refusal

# A refused expression fails the run, naming the expression
for expr in ["int(a)", "math.floor(a)", "a * pi", "a and b", "not a", "0 < a < 5", "a +", "a = 1", "__import__('os')"]:
    msg = raises(expr, a=1, b=1)
    assert msg and expr in msg, (expr, msg)
assert isinstance(RefusedExpression("x"), ValueError)
try:
    safe_math("int(a)", {"a": 1})
    raise AssertionError("int() should be refused")
except RefusedExpression:
    pass

# A refused call in a branch that does not run is not reached (evaluation is lazy, as before)
assert node("a if a > 0 else int(a)", a=1) == 1

print("test_safe_math: all checks passed")
