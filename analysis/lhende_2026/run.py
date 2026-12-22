"""Run from a local checkout with the input layout described in README.md."""

from pathlib import Path
import subprocess, sys, os
import numpy as np

D = Path(__file__).resolve().parent


def run(module, *args):
    subprocess.run(
        [sys.executable, D / module, *args],
        check=True,
        cwd=D,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the scientific checks are enabled.")
    run("Benchmark/compare.py")
    run("Benchmark/figure.py")
    run("SAR/sar.py", "upload/S02_sar_control_metrics.tif")
    run("Coverage/analysis.py")
    run("Coverage/plot.py")
    run(
        "Verification/verify.py",
        sys.argv[1] if len(sys.argv) > 1 else "raw",
        "upload/R03_optical_change_metrics_RETRY.tif",
    )
    run("Verification/plot.py")
    import csv

    def read(p):
        with open(p, newline="") as f:
            return list(csv.reader(f))

    for sub, name in [
        ("Benchmark", "benchmark"),
        ("SAR", "paired_differences"),
        ("Coverage", "bounds"),
        ("Verification", "same_tile"),
        ("Verification", "paired"),
    ]:
        actual = read(D / sub / (name + ".csv"))
        expected = read(D / "reference" / (name + ".csv"))
        assert len(actual) == len(expected) and actual[0] == expected[0], name
        for a, b in zip(actual[1:], expected[1:]):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                if x != y:
                    np.testing.assert_allclose(
                        float(x), float(y), atol=1e-7, rtol=1e-6, err_msg=name
                    )
    print("All five reference tables agree.")
