"""Stellar flares: M dwarfs and their L-dwarf twin."""

import numpy as np
from astropy import units as u
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.mdwarf_flare_model import MDwarfFlareModel, MDwarfSamplerKowalski2013

from crazy_u.models import register_model
from crazy_u.models.common import radec_sampler, t0_sampler


# --------------------------------------------------------------------------------------
# Stellar flares
# --------------------------------------------------------------------------------------
def _flare(survey, *, temp, radius_rsun, amplitude, distance_pc, label):
    """A stellar flare (MDwarfFlareModel) on a star with uniform temp (K), radius (Rsun) and
    distance (pc), and a lognormal amplitude (median, sigma of ln)."""
    radec = radec_sampler(survey, f"{label}_radec")
    kowalski = MDwarfSamplerKowalski2013(node_label=f"{label}_kowalski2013")
    return MDwarfFlareModel(
        star_temp=NumpyRandomFunc("uniform", low=temp[0], high=temp[1]),
        star_radius=NumpyRandomFunc(
            "uniform", low=radius_rsun[0] * u.R_sun.to(u.cm), high=radius_rsun[1] * u.R_sun.to(u.cm)
        ),
        flare_fwhm=NumpyRandomFunc("uniform", low=2.0 / 1440, high=60.0 / 1440),  # days
        flare_amplitude=NumpyRandomFunc("lognormal", mean=np.log(amplitude[0]), sigma=amplitude[1]),
        flare_temp=kowalski.t_peak,
        balmer_jump_ratio=kowalski.balmer_jump_ratio,
        t0=t0_sampler(survey),
        ra=radec.ra,
        dec=radec.dec,
        distance=NumpyRandomFunc("uniform", low=distance_pc[0], high=distance_pc[1]),
        node_label="source",
    )


@register_model("mdwarf_flare", obs_time_window_offset=(-1.0, 1.0), drop_empty_rows=True)
def mdwarf_flare(survey):
    """M-dwarf flare with Kowalski et al. (2013) flare temperature and Balmer jump."""
    return _flare(
        survey,
        temp=(2800.0, 3800.0),
        radius_rsun=(0.1, 0.5),
        amplitude=(0.3, 1.0),
        distance_pc=(10.0, 1000.0),
        label="mdwarf",
    )


@register_model("ldwarf_flare", twin_of="mdwarf_flare", obs_time_window_offset=(-1.0, 1.0), drop_empty_rows=True)
def ldwarf_flare(survey):
    """L-dwarf flare: cooler, smaller star and a larger amplitude prior."""
    return _flare(
        survey,
        temp=(1800.0, 2400.0),
        radius_rsun=(0.08, 0.12),
        amplitude=(3.0, 1.5),
        distance_pc=(5.0, 200.0),
        label="ldwarf",
    )
