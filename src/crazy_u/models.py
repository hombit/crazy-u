"""Registry of the simulated models.

A model is registered as a factory: ``factory(survey) -> lightcurvelynx model``. The factory
runs inside the worker, so nothing heavy is pickled, and it gets the SurveyInfo so it can draw
t0 within the survey span and (RA, Dec) within its footprint.

Each registration also carries the keyword arguments for ``simulate_lightcurves`` that are
specific to the model, typically the observation time window around t0.

Parameter priors below are placeholders until the model list is settled.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: Callable
    simulate_kwargs: dict = field(default_factory=dict)


MODELS: dict[str, ModelSpec] = {}


def register_model(name, **simulate_kwargs):
    """Decorator registering a model factory under the given name."""

    def decorator(factory):
        if name in MODELS:
            raise ValueError(f"Model {name!r} is already registered")
        MODELS[name] = ModelSpec(name=name, factory=factory, simulate_kwargs=simulate_kwargs)
        return factory

    return decorator


def get_model(name):
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"Unknown model {name!r}, known: {list(MODELS)}") from None


def _t0_sampler(survey):
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

    times = np.asarray(survey.obstable["time"])
    return NumpyRandomFunc("uniform", low=times.min(), high=times.max())


def _radec_sampler(survey, label):
    from lightcurvelynx.math_nodes.ra_dec_sampler import ObsTableUniformRADECSampler

    return ObsTableUniformRADECSampler(survey.obstable, node_label=label)


@register_model("constant", obs_time_window_offset=(-30.0, 30.0))
def constant(survey):
    """Flat-SED constant source: a smoke test for the pipeline, not science."""
    from lightcurvelynx.models.basic_models import ConstantSEDModel

    radec = _radec_sampler(survey, "constant_radec")
    return ConstantSEDModel(
        brightness=1e4,
        t0=_t0_sampler(survey),
        ra=radec.ra,
        dec=radec.dec,
        redshift=0.0,
        node_label="source",
    )


@register_model("mdwarf_flare", obs_time_window_offset=(-1.0, 1.0))
def mdwarf_flare(survey):
    """M-dwarf flare with Kowalski et al. (2013) flare temperature and Balmer jump."""
    from astropy import units as u
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
    from lightcurvelynx.models.mdwarf_flare_model import MDwarfFlareModel, MDwarfSamplerKowalski2013

    radec = _radec_sampler(survey, "mdwarf_radec")
    kowalski = MDwarfSamplerKowalski2013(node_label="kowalski2013")
    return MDwarfFlareModel(
        star_temp=NumpyRandomFunc("uniform", low=2800.0, high=3800.0),
        star_radius=NumpyRandomFunc("uniform", low=0.1 * u.R_sun.to(u.cm), high=0.5 * u.R_sun.to(u.cm)),
        flare_fwhm=NumpyRandomFunc("uniform", low=2.0 / 1440, high=60.0 / 1440),  # days
        flare_amplitude=NumpyRandomFunc("lognormal", mean=np.log(0.3), sigma=1.0),
        flare_temp=kowalski.t_peak,
        balmer_jump_ratio=kowalski.balmer_jump_ratio,
        t0=_t0_sampler(survey),
        ra=radec.ra,
        dec=radec.dec,
        distance=NumpyRandomFunc("uniform", low=10.0, high=1000.0),  # pc
        node_label="source",
    )


# The LFBOT model raises for times <= t0, so the window starts just after t0.
@register_model("lfbot", obs_time_window_offset=(1e-3, 200.0))
def lfbot(survey):
    """Luminous fast blue optical transient, Metzger (2022) WR-BH merger model."""
    from astropy.cosmology import Planck18
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
    from lightcurvelynx.models.lfbot_model import LFBOTModel

    radec = _radec_sampler(survey, "lfbot_radec")
    return LFBOTModel(
        t0=_t0_sampler(survey),
        ra=radec.ra,
        dec=radec.dec,
        redshift=NumpyRandomFunc("uniform", low=0.01, high=0.3),
        cosmology=Planck18,
        node_label="source",
    )
