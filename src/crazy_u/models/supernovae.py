"""Supernovae: SNe Ia, SNe II and SLSNe, with their rare twins."""

import sncosmo
from astropy.cosmology import Planck18
from lightcurvelynx.astro_utils.snia_utils import DistModFromRedshift, X0FromDistMod
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.multi_object_model import RandomMultiObjectModel
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.utils.extrapolate import LinearDecay

from crazy_u.models import register_model
from crazy_u.models.common import (
    SN_IA_ABS_MAG,
    SN_II_PEAK_ABS_MAG_R,
    SN_II_TEMPLATES,
    prior_node,
    radec_sampler,
    redback_model,
    t0_sampler,
    with_igm,
)
from crazy_u.models.effects import U_ONLY_WINDOW_AA, add_rest_uv_mag_effect
from crazy_u.models.rates import redshift_sampler

# --------------------------------------------------------------------------------------
# SNe Ia
# --------------------------------------------------------------------------------------
_IA_WINDOW = (-50.0, 150.0)  # observer-frame days around B max


@register_model("sn_ia_salt3", obs_time_window_offset=_IA_WINDOW)
def sn_ia_salt3(survey):
    """SN Ia, SALT3 with UV extrapolated below 2000 A rest; Planck18 distances (Tripp relation)."""
    radec = radec_sampler(survey, "salt3_radec")
    redshift = redshift_sampler("sn_ia")
    x1 = NumpyRandomFunc("normal", loc=0.0, scale=1.0)
    c = NumpyRandomFunc("normal", loc=0.0, scale=0.1)
    x0 = X0FromDistMod(
        distmod=DistModFromRedshift(redshift, H0=Planck18.H0.value, Omega_m=Planck18.Om0),
        x1=x1,
        c=c,
        alpha=0.14,
        beta=3.1,
        m_abs=prior_node(SN_IA_ABS_MAG),
        node_label="x0",
    )
    model = SncosmoWrapperModel(
        "salt3",
        t0=t0_sampler(survey, before=50.0),
        x0=x0,
        x1=x1,
        c=c,
        ra=radec.ra,
        dec=radec.dec,
        redshift=redshift,
        # SALT3 starts at 2000 A rest: u is covered to z ~ 0.6; fade linearly to zero below.
        wave_extrapolation=(LinearDecay(decay_width=1000.0), LinearDecay(decay_width=1000.0)),
        node_label="source",
    )
    return with_igm(model)


@register_model("sn_ia_salt3_early_uv", twin_of="sn_ia_salt3", obs_time_window_offset=_IA_WINDOW)
def sn_ia_salt3_early_uv(survey):
    """SN Ia, SALT3 +2u at rest -18 to -15 d from B max (about the first 3 d after explosion).

    The excess covers the rest-frame wavelengths observed in u only (U_ONLY_WINDOW_AA)."""
    return add_rest_uv_mag_effect(
        sn_ia_salt3(survey), -2.0, uv_phase_start=-18.0, uv_phase_end=-15.0, observed_window=U_ONLY_WINDOW_AA
    )


@register_model("sn_ia_arnett", obs_time_window_offset=(1e-3, 200.0))
def sn_ia_arnett(survey):
    """SN Ia, Arnett model with redback's cutoff blackbody (redback type_1a)."""
    return redback_model(survey, source="type_1a", rate_class="sn_ia", label="arnett", t0_before=30.0)


# --------------------------------------------------------------------------------------
# SNe II
# --------------------------------------------------------------------------------------
def _sncosmo_template_amplitude(source_name):
    """sncosmo amplitude for a template, given redshift and peak absolute Bessell R (AB) mag."""
    peak_at_unit_amplitude = sncosmo.get_source(source_name).peakmag("bessellr", "ab")

    def amplitude(redshift, abs_mag):
        distmod = Planck18.distmod(redshift).value
        return 10.0 ** (-0.4 * (abs_mag + distmod - peak_at_unit_amplitude))

    return amplitude


@register_model("sn_ii", obs_time_window_offset=(-30.0, 250.0))
def sn_ii(survey):
    """SN II, a random V19 (Vincenzi et al. 2019, UV-extended) sncosmo template."""

    radec = radec_sampler(survey, "sn_ii_radec")
    redshift = redshift_sampler("sn_ii")
    t0 = t0_sampler(survey, before=250.0)
    abs_mag = prior_node(SN_II_PEAK_ABS_MAG_R)
    templates = []
    for i, name in enumerate(SN_II_TEMPLATES):
        amplitude = FunctionNode(
            _sncosmo_template_amplitude(name), redshift=redshift, abs_mag=abs_mag, node_label=f"amp_{i}"
        )
        template = SncosmoWrapperModel(
            name,
            amplitude=amplitude,
            t0=t0,
            ra=radec.ra,
            dec=radec.dec,
            redshift=redshift,
            node_label=f"template_{i}",
        )
        templates.append(with_igm(template))
    # Observer-frame effects on a multi-object model act on band fluxes, so the IGM (which
    # needs wavelengths) is added to each component instead.
    return RandomMultiObjectModel(templates, ra=radec.ra, dec=radec.dec, t0=t0, redshift=redshift, node_label="source")


@register_model("sn_ii_shock_cooling", twin_of="sn_ii", obs_time_window_offset=(1e-3, 250.0))
def sn_ii_shock_cooling(survey):
    """SN II with RSG shock cooling (redback Sapir & Waxman + Arnett)."""
    return redback_model(
        survey, source="shockcooling_sapirwaxman_and_arnett", rate_class="sn_ii", label="shock_cooling", t0_before=30.0
    )


@register_model("unnova", twin_of="sn_ii", obs_time_window_offset=(1e-3, 400.0))
def unnova(survey):
    """Failed SN: weak breakout (Piro 2013 scale), -1u at rest 10-365 d."""
    model = redback_model(
        survey,
        source="shock_cooling",
        rate_class="unnova",
        priors="unnova_shock_cooling",
        label="unnova",
        t0_before=30.0,
    )
    return add_rest_uv_mag_effect(model, 1.0, uv_phase_start=10.0, uv_phase_end=365.0)


# --------------------------------------------------------------------------------------
# SLSNe: an ordinary class with a UV twin
# --------------------------------------------------------------------------------------
_SLSN_WINDOW = (1e-3, 1000.0)  # observer-frame days after t0 (explosion)


@register_model("slsn", obs_time_window_offset=_SLSN_WINDOW)
def slsn(survey):
    """SLSN, redback magnetar model with cutoff blackbody; rest cutoff 2000-4000 A."""
    return redback_model(survey, source="slsn", rate_class="slsn", label="slsn", t0_before=100.0)


@register_model("slsn_uv", twin_of="slsn", obs_time_window_offset=_SLSN_WINDOW)
def slsn_uv(survey):
    """SLSN with a UV excess in the rest-frame wavelengths observed in u (U_ONLY_WINDOW_AA)."""
    return add_rest_uv_mag_effect(slsn(survey), -1.0, observed_window=U_ONLY_WINDOW_AA)
