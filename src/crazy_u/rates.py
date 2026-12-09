"""Volumetric rates, redshift distributions and expected counts for extragalactic classes.

The expected number of events in a survey is

    N = (Omega / 4 pi) * T * integral_0^zmax R0 f(z) / (1+z) dV_c/dz dz,

with R0 the local rate, f(z) its evolution, (1+z) the time dilation of the rate, T the survey
duration in the observer frame and Omega the survey area. The redshift distribution of the
events is the integrand normalised to one.

Rates are not used for the number of simulated objects: counts are set in the run config to give
enough events for the anomaly-detection analysis. They only set the shape of the redshift
distribution, which is truncated at zmax: roughly where the class's peak still reaches u ~ 23.5
in a single LSST visit. Beyond that the u band would see nothing, and the anomaly is invisible by
construction. Local rate values are standard literature numbers, not re-checked here.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from astropy.cosmology import Planck18

FULL_SKY_DEG2 = 41252.96


def madau_dickinson_sfr(z):
    """Cosmic star-formation history shape (Madau & Dickinson 2014, eq. 15), normalised at z=0."""
    z = np.asarray(z, dtype=float)
    return (1 + z) ** 2.7 / (1 + ((1 + z) / 2.9) ** 5.6) * (1 + (1 / 2.9) ** 5.6)


def constant(z):
    return np.ones_like(np.asarray(z, dtype=float))


def power_law_1p5(z):
    """(1+z)^1.5: a rough SN Ia rate evolution to z ~ 1 (placeholder)."""
    return (1 + np.asarray(z, dtype=float)) ** 1.5


@dataclass(frozen=True)
class RateSpec:
    rate0: float  # events Mpc^-3 yr^-1 at z = 0 (rest frame)
    evolution: Callable
    zmax: float
    zmin: float = 0.001
    reference: str = ""


_CCSN = 1.01e-4  # Perley et al. 2020 (verify)

RATES = {
    "sn_ia": RateSpec(2.35e-5, power_law_1p5, 0.3, reference="Perley+2020 (verify)"),
    "sn_ii": RateSpec(0.7 * _CCSN, madau_dickinson_sfr, 0.15, reference="0.7 x CCSN, Perley+2020 (verify)"),
    "lfbot": RateSpec(1e-3 * _CCSN, madau_dickinson_sfr, 0.4, reference="<~0.1% of CCSN, Ho+2023 (unverified)"),
    "tde": RateSpec(3.2e-7, constant, 0.4, reference="Yao+2023"),
    "slsn": RateSpec(3.5e-8, madau_dickinson_sfr, 1.0, reference="Frohmaier+2021 (verify)"),
}

# Fraction of the parent rate used for every UV-modified ("*") twin.
TWIN_FRACTION = 0.01


def _grid(spec, n=2000):
    z = np.linspace(spec.zmin, spec.zmax, n)
    dvdz = Planck18.differential_comoving_volume(z).value * 4 * np.pi  # Mpc^3 per unit z, full sky
    integrand = spec.rate0 * spec.evolution(z) / (1 + z) * dvdz  # events yr^-1 per unit z
    return z, integrand


def expected_count(rate_class, area_deg2, duration_yr, fraction=1.0):
    """Expected number of events of a class within area and observer-frame duration."""
    z, integrand = _grid(RATES[rate_class])
    return fraction * np.trapezoid(integrand, z) * duration_yr * area_deg2 / FULL_SKY_DEG2


@lru_cache(maxsize=None)
def redshift_pdf(rate_class):
    """Normalised redshift PDF of the events of a class, as an (z, pdf) pair of arrays."""
    z, integrand = _grid(RATES[rate_class])
    return z, integrand / np.trapezoid(integrand, z)


def redshift_sampler(rate_class):
    """A LightCurveLynx node sampling redshifts from the class's event distribution."""
    from lightcurvelynx.math_nodes.scipy_random import SamplePDF
    from scipy.interpolate import interp1d

    z, pdf = redshift_pdf(rate_class)
    return SamplePDF(interp1d(z, pdf, bounds_error=False, fill_value=0.0), domain=(z[0], z[-1]))
