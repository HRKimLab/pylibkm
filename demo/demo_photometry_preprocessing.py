"""Port of libkm/libff/demo_photometry_preprocessing.m: preprocess the example
photometry signal with the debug figure on. Writes validation/demo/py_ff_01_preprocess.png."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import scipy.io

from libff import preprocess_photometry

EX = Path(r"Z:\km_lab\libkm\libff\example_photometry_signal.mat")
OUT = Path(__file__).parents[1] / "validation" / "demo"


def main():
    d = scipy.io.loadmat(EX)
    _, fig = preprocess_photometry(d["rawG"], d["rawR"], debug=True)
    fig.savefig(OUT / "py_ff_01_preprocess.png", dpi=110)


if __name__ == "__main__":
    main()
