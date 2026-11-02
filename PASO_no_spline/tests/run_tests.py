import importlib.util
import inspect
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# Kaggle mounts uploaded datasets under their slug, which need not equal the
# Python package name. Register this exact snapshot as a package before tests.
if "PASO_no_spline" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "PASO_no_spline",
        PACKAGE_ROOT / "__init__.py",
        submodule_search_locations=[str(PACKAGE_ROOT)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["PASO_no_spline"] = package
    spec.loader.exec_module(package)

from PASO_no_spline.tests import test_paso_no_spline


def main():
    failures = []
    tests = [
        (name, function)
        for name, function in inspect.getmembers(
            test_paso_no_spline, inspect.isfunction
        )
        if name.startswith("test_")
    ]
    for name, function in tests:
        try:
            function()
            print("PASS", name, flush=True)
        except Exception as error:  # pragma: no cover - command-line reporting
            failures.append((name, repr(error)))
            print("FAIL", name, repr(error), flush=True)
    if failures:
        raise SystemExit(
            "{} PASO no-spline tests failed: {}".format(len(failures), failures)
        )
    print("All {} PASO no-spline tests passed.".format(len(tests)), flush=True)


if __name__ == "__main__":
    main()
