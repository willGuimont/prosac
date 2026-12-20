# RANSAC and PROSAC algorithms in python

This package provides an implementation of the RANSAC and PROSAC algorithms in Python.
This implementation draws inspiration from [prosac.c](http://devernay.free.fr/vision/src/prosac.c).

Explanation of the PROSAC algorithm can be found
at: [willguimont.com/blog/prosac-algorithm/](https://willguimont.com/blog/prosac-algorithm/)
and [PROSAC](https://willguimont.com/projects/prosac/).

## Installation

```bash
pip install prosac
```

## Usage

See [`examples/fourier_model.py`](examples/fourier_model.py) for a full example comparing PROSAC and RANSAC on a
5-parameter Fourier model with 80% outliers:

![PROSAC vs RANSAC comparison on a 5-parameter Fourier model with 80% outliers](examples/prosac_vs_ransac.png)

## Installation from source

Add the following line in your `requirements.txt`:

```
git+https://github.com/willGuimont/PROSAC
```
