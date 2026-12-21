"""Unit and scale checks of model parameters: peak absolute magnitudes in physical ranges."""

import numpy as np
import pytest
from astropy.cosmology import Planck18
from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.models.lfbot_model import LFBOTModel
from lightcurvelynx.models.redback_models import RedbackWrapperModel

from crazy_u.models import get_model
from crazy_u.models.common import PRIORS
from crazy_u.models.lfbot import _ODE_START_S, FixedLFBOTModel


@pytest.fixture(scope="module")
def passbands():
    return PassbandGroup.from_preset("LSST")


def _peak_abs_mag(model, passbands, band, phases, z):
    times = phases * (1 + z)
    state = model.sample_parameters(num_samples=1)
    flux = model.evaluate_bandfluxes(passbands, times, np.full(len(times), band), state)
    return 31.4 - 2.5 * np.log10(np.max(flux)) - Planck18.distmod(z).value + 2.5 * np.log10(1 + z)


def _mid_prior(name):
    """PRIORS[name] with every distribution replaced by the middle of its range."""
    out = {}
    for key, prior in PRIORS[name].items():
        if isinstance(prior, tuple):
            dist, kw = prior
            assert dist == "uniform", key
            out[key] = 0.5 * (kw["low"] + kw["high"])
        else:
            out[key] = prior
    return out


@pytest.mark.parametrize(
    "source,priors,mag_range",
    [
        # redback units: radius in 1e13 cm, v_shock in km/s.
        ("shockcooling_sapirwaxman_and_arnett", "shockcooling_sapirwaxman_and_arnett", (-18.5, -15.5)),
        ("shock_cooling", "unnova_shock_cooling", (-13.0, -10.0)),
    ],
)
def test_redback_peak_abs_mag(passbands, source, priors, mag_range):
    z = 0.02
    model = RedbackWrapperModel(
        source,
        parameters=_mid_prior(priors) | {"redshift": z},
        t0=0.0,
        ra=0.0,
        dec=0.0,
        phase_bounds=(1e-3, None),
        node_label="source",
    )
    mag = _peak_abs_mag(model, passbands, "g", np.linspace(0.1, 60.0, 120), z)
    assert mag_range[0] < mag < mag_range[1]


def test_lfbot_independent_of_first_time(passbands):
    """The LFBOT energy ODE must not restart from zero at the first requested time."""
    model = FixedLFBOTModel(
        t0=0.0, ra=0.0, dec=0.0, redshift=0.05, cosmology=Planck18, WR_mass=20.0, BH_mass=10.0, node_label="s"
    )
    state = model.sample_parameters(num_samples=1)
    full = np.concatenate([np.geomspace(0.01, 1.0, 10), np.arange(2.0, 40.0, 2.0)])
    late = full[full >= 10.0]
    flux_full = model.evaluate_bandfluxes(passbands, full, np.full(len(full), "g"), state)
    flux_late = model.evaluate_bandfluxes(passbands, late, np.full(len(late), "g"), state)
    np.testing.assert_allclose(flux_late, flux_full[full >= 10.0], rtol=1e-3)


def test_fast_lfbot_matches_parent_solver():
    """The cached, precomputed ODE solve must reproduce LightCurveLynx's solver (from an early start)."""

    model = FixedLFBOTModel(t0=0.0, ra=0.0, dec=0.0, redshift=0.2, cosmology=Planck18, node_label="lfbot")
    times = np.sort(np.random.default_rng(0).uniform(0.3, 300, 40)) * 86400
    grid = np.concatenate([[0.5 * min(times.min(), _ODE_START_S)], times, [times.max()]])
    for seed in range(3):
        state = model.sample_parameters(num_samples=1, rng_info=np.random.default_rng(seed))
        _, slow_ref = LFBOTModel._fbot_luminosity(model, grid, state)
        _, fast = model._fbot_luminosity(times, state)
        for ref_padded, new in zip(slow_ref, fast):
            ref = ref_padded[1:-1]
            keep = ref > 1e-6 * ref.max()
            # Both solvers use rtol=1e-6 per step but integrate different variables (log t here),
            # so far below the peak they agree to ~1e-4 relative, depending on the scipy version;
            # relative to the peak, which is what the light curve sees, they agree far better.
            np.testing.assert_allclose(new[keep], ref[keep], rtol=1e-4, atol=1e-6 * ref.max())


def test_slsn_is_ordinary():
    assert not get_model("slsn").is_uv_anomaly
    assert get_model("slsn_uv").is_uv_anomaly and get_model("slsn_uv").twin_of == "slsn"
