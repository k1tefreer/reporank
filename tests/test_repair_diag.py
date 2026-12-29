import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("repair_diag", Path(__file__).parents[1] / "scripts" / "repair_diag.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)

FILE = "class A:\n    '''doc'''\n\n    x = 1\n\n    def f(self):\n        return 1\n"


def cat(search):
    return D.classify(search, FILE)[0]


def test_ok():
    assert cat("    def f(self):\n        return 1") == "ok"


def test_ellipsis():
    assert cat("class A:\n    ...\n    def f(self):") == "ellipsis"


def test_gap():
    assert cat("class A:\n    def f(self):") == "gap"


def test_indent():
    assert cat("def f(self):\n    return 1") == "indent"


def test_invented():
    assert cat("    def g(self):\n        return 2") == "invented"


def test_wrong_file():
    assert D.classify("x", None)[0] == "wrong_file"
