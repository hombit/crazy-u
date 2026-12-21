"""Redshift distributions of the extragalactic classes.

Counts are not modelled (they come from the run config); a class's rate only shapes its
redshift distribution. The number of events per unit redshift in a survey of fixed
observer-frame duration is

    dN/dz  propto  R0 f(z) / (1+z) dV_c/dz,

with f(z) the evolution of the local rate R0 and (1+z) the time dilation of the rate. The
distribution is normalised on zmin < z < zmax, where zmax is roughly where the class's peak
still reaches u ~ 23.5 in a single LSST visit: beyond it the u band sees nothing, and a UV
anomaly is invisible by construction. R0 does not affect the shape; it is kept for reference.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
from astropy.cosmology import Planck18


def madau_dickinson_sfr(z):
    """Cosmic star-formation history shape (Madau & Dickinson 2014, eq. 15), normalised at z=0."""
    z = np.asarray(z, dtype=float)
    return (1 + z) ** 2.7 / (1 + ((1 + z) / 2.9) ** 5.6) * (1 + (1 / 2.9) ** 5.6)


def constant(z):
    return np.ones_like(np.asarray(z, dtype=float))


def power_law_1p5(z):
    """(1+z)^1.5: a rough SN Ia rate evolution to z ~ 1."""
    return (1 + np.asarray(z, dtype=float)) ** 1.5


@dataclass(frozen=True)
class RateSpec:
    rate0: float  # events Mpc^-3 yr^-1 at z = 0 (rest frame)
    evolution: Callable
    zmax: float
    zmin: float = 0.001
    reference: str = ""


# rate0 and reference are approximate literature values, kept for reference only: rate0 does not
# change the normalised redshift distributions. The values have not been checked against the papers.
_CCSN = 1.01e-4  # Perley et al. 2020

RATES = {
    "sn_ia": RateSpec(2.35e-5, power_law_1p5, 0.3, reference="Perley+2020"),
    "sn_ii": RateSpec(0.7 * _CCSN, madau_dickinson_sfr, 0.15, reference="0.7 x CCSN, Perley+2020"),
    # Failed SNe (unnovae, twin of sn_ii): only the redshift shape matters. Peak M ~ -10.5 to -12
    # reaches u ~ 23.5 only to z ~ 0.02-0.03; with sn_ii's zmax = 0.15 they are all undetectable.
    "unnova": RateSpec(0.7 * _CCSN, madau_dickinson_sfr, 0.03, reference="as sn_ii, zmax for M ~ -11"),
    "lfbot": RateSpec(1e-3 * _CCSN, madau_dickinson_sfr, 0.4, reference="<~0.1% of CCSN, Ho+2023"),
    "tde": RateSpec(3.2e-7, constant, 0.6, reference="Yao+2023"),
    "slsn": RateSpec(3.5e-8, madau_dickinson_sfr, 1.0, reference="Frohmaier+2021"),
}

# Default fraction of the parent's count for a twin without its own count.
TWIN_FRACTION = 0.01


def _grid(spec, n=2000):
    z = np.linspace(spec.zmin, spec.zmax, n)
    dvdz = Planck18.differential_comoving_volume(z).value * 4 * np.pi  # Mpc^3 per unit z, full sky
    integrand = spec.rate0 * spec.evolution(z) / (1 + z) * dvdz  # events yr^-1 per unit z
    return z, integrand


@cache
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
