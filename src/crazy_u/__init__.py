"""Simulations of rare transients and variables with distinctive u-band light curves on Rubin OpSims."""

import os

# light-curve's Bazin fits (Ceres) log every failed fit to stderr through glog, and failed fits are
# expected (NaN features). glog reads this when light_curve loads: set it before any submodule.
os.environ.setdefault("GLOG_minloglevel", "3")
