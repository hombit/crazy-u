"""Registry of the simulated models: ordinary classes and their UV-modified ("*") twins.

A model is registered as a factory ``factory(survey) -> lightcurvelynx model``. Factories run
inside the worker, so nothing heavy is pickled; they get the SurveyInfo to draw t0 within the
survey span and (RA, Dec) within its footprint. Each registration also records:

* ``rate_class``: the class in crazy_u.rates whose redshift distribution it uses;
* ``twin_of``: the parent of a "*" twin, whose count it takes a fraction of (see cli.resolve_counts);
* ``is_uv_anomaly``: whether the population is a UV anomaly ("*"), written to every output row;
  True for all twins and for classes that are UV anomalies by themselves (SLSNe);
* ``simulate_kwargs``: model-specific simulate_lightcurves arguments (time windows).

Counts are not modelled here: they come from the run config.

The plan (models, UV changes, phase windows, decisions) is on the plan page linked in the
README. All population priors in PRIORS are placeholders to be replaced by literature values.

Sign convention: "+X u" (X mag brighter in the UV) is uv_delta_mag = -X.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: Callable
    rate_class: str | None = None
    twin_of: str | None = None
    is_uv_anomaly: bool = False
    simulate_kwargs: dict = field(default_factory=dict)


MODELS: dict[str, ModelSpec] = {}


def register_model(name, *, rate_class=None, twin_of=None, is_uv_anomaly=None, **simulate_kwargs):
    """Decorator registering a model factory.

    ``twin_of`` marks a "*" twin of another model; ``is_uv_anomaly`` defaults to whether it is one.
    """

    def decorator(factory):
        if name in MODELS:
            raise ValueError(f"Model {name!r} is already registered")
        MODELS[name] = ModelSpec(
            name=name,
            factory=factory,
            rate_class=rate_class,
            twin_of=twin_of,
            is_uv_anomaly=twin_of is not None if is_uv_anomaly is None else is_uv_anomaly,
            simulate_kwargs=simulate_kwargs,
        )
        return factory

    return decorator


def prefetch_model_data():
    """Download the sncosmo model data the models use, once, before workers start.

    sncosmo fetches sources into its cache on first use; many workers doing so at once race.
    """
    import sncosmo

    for source in ("salt3", *SN_II_TEMPLATES):
        sncosmo.get_source(source)
        print(f"sncosmo {source}: cached")


def get_model(name):
    """The registered ModelSpec of a model name."""
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"Unknown model {name!r}, known: {list(MODELS)}") from None


# --------------------------------------------------------------------------------------
# Placeholder population priors: (distribution, kwargs) for NumpyRandomFunc, or constants.
# Redback's own default priors are fitting ranges, not populations: they give e.g.
# SNe Ia at M ~ -13, so every redback model below overrides the key parameters here.
# --------------------------------------------------------------------------------------
PRIORS = {
    "type_1a": {  # Arnett Ia with cutoff blackbody: M_Ni = f_nickel * mej ~ 0.3-0.8 Msun
        "f_nickel": ("uniform", dict(low=0.3, high=0.6)),
        "mej": ("uniform", dict(low=1.0, high=1.4)),
        "vej": ("uniform", dict(low=9000.0, high=13000.0)),
        "kappa": 0.1,
        "kappa_gamma": 10.0,
        "temperature_floor": 3000.0,
        "line_amplitude": 0.3,
        "line_wavelength": 7.5e3,
        "line_width": 500.0,
    },
    "shockcooling_sapirwaxman_and_arnett": {  # RSG progenitor
        # redback units: radius in 1e13 cm, v_shock in km/s. 2.1-7.0e13 cm = 300-1000 Rsun (RSGs).
        # v_shock is also the Arnett ejecta and photosphere velocity: 2000-5000 km/s covers
        # v_s* ~ 0.6-1.6 x 10^8.5 cm/s of Sapir & Waxman (2017) RSG fits and SN II photospheric
        # velocities; with 1e13 cm radii it gives SN II-like peaks, M ~ -16 to -18.
        "radius": ("uniform", dict(low=2.1, high=7.0)),  # 1e13 cm
        "m_env": ("uniform", dict(low=3.0, high=10.0)),
        "v_shock": ("uniform", dict(low=2000.0, high=5000.0)),  # km/s
        "f_rho": ("uniform", dict(low=0.5, high=1.5)),
        "f_nickel": ("uniform", dict(low=0.002, high=0.01)),
        "mej": ("uniform", dict(low=8.0, high=15.0)),
        "kappa": 0.34,
        "kappa_gamma": 10.0,
        "temperature_floor": 4000.0,
    },
    "unnova_shock_cooling": {  # weak breakout, Piro (2013) scale: 1e40-41 erg/s, ~1e4 K
        "log10_energy": ("uniform", dict(low=47.0, high=48.0)),
        "log10_radius": ("uniform", dict(low=13.3, high=13.7)),
        # Units: erg, cm, Msun (log10). Ejected envelope 0.3-3 Msun (Piro 2013; Lovegrove &
        # Woosley 2013 eject ~1 Msun): peak M ~ -10.5 to -12, so z_max is 0.03 (rates.py).
        # Note redback's shock_cooling grid ends at 30 d (observer): no flux after that.
        "log10_mass": ("uniform", dict(low=-0.5, high=0.5)),
        "nn": 10.0,
        "delta": 1.1,
    },
    "tde_analytical": {
        # redback's l0 is L_bol at t = 1 s (L = l0 t^-5/3 after t_0_turn), so we sample the
        # plateau luminosity L(t_0_turn) and derive l0 in _priors. Optical TDEs: 1e43-1e45 erg/s.
        "log10_l_turn": ("uniform", dict(low=43.3, high=44.7)),
        "t_0_turn": ("uniform", dict(low=10.0, high=30.0)),  # days, ~ TDE rise times
        "mej": ("uniform", dict(low=0.1, high=1.0)),
        "vej": ("uniform", dict(low=5000.0, high=15000.0)),
        "kappa": 0.34,
        "kappa_gamma": 10.0,
        # With TemperatureFloor the floor sets T for most of the flare. Optical TDEs stay hot,
        # T_bb ~ 1.5-4e4 K (van Velzen et al. 2021; Hammerstein et al. 2023), not ~1e4 K.
        "temperature_floor": ("uniform", dict(low=15000.0, high=35000.0)),  # K
        # redback's CutoffBlackbody default (3000 A rest, the SLSN line-blanketing cutoff) would
        # suppress the TDE UV; optical TDE UV spectra are close to blackbody (e.g. van Velzen
        # et al. 2021), so the cutoff is moved blueward of anything LSST sees at z <= 0.4.
        "cutoff_wavelength": 1000.0,  # Angstrom, rest
    },
    "slsn": {
        "p0": ("uniform", dict(low=1.0, high=5.0)),  # ms
        "bp": ("uniform", dict(low=0.3, high=3.0)),  # 1e14 G
        "mass_ns": 1.4,
        "theta_pb": 1.0,
        "mej": ("uniform", dict(low=2.0, high=10.0)),
        "vej": ("uniform", dict(low=5000.0, high=12000.0)),
        "kappa": 0.1,
        "kappa_gamma": 0.1,
        "temperature_floor": 5000.0,
        "cutoff_wavelength": ("uniform", dict(low=2000.0, high=4000.0)),  # Angstrom, rest
    },
}

SN_IA_ABS_MAG = ("normal", dict(loc=-19.3, scale=0.12))
SN_II_PEAK_ABS_MAG_R = ("normal", dict(loc=-16.7, scale=1.0))
SN_II_TEMPLATES = ("v19-2016bkv", "v19-2013fs", "v19-2004et", "v19-2009ib")
LFBOT_PLATEAU_LUMINOSITY = ("lognormal", dict(mean=np.log(1e40), sigma=0.5))  # erg/s, verify


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _prior(value):
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

    if isinstance(value, tuple):
        dist, kwargs = value
        return NumpyRandomFunc(dist, **kwargs)
    return value


def _priors(name):
    params = {key: _prior(value) for key, value in PRIORS[name].items()}
    if "log10_l_turn" in params:
        from lightcurvelynx.math_nodes.basic_math_node import BasicMathNode

        params["l0"] = BasicMathNode(
            "10.0 ** logl * (tturn * 86400.0) ** (5.0 / 3.0)",
            logl=params.pop("log10_l_turn"),
            tturn=params["t_0_turn"],
            node_label=f"{name}_l0",
        )
    return params


def _t0_sampler(survey, before=0.0):
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

    times = np.asarray(survey.obstable["time"])
    return NumpyRandomFunc("uniform", low=times.min() - before, high=times.max())


def _radec(survey, label):
    from lightcurvelynx.math_nodes.ra_dec_sampler import ObsTableUniformRADECSampler

    return ObsTableUniformRADECSampler(survey.obstable, node_label=label)


def _with_igm(model):
    from crazy_u.effects import MadauIGMEffect

    model.add_effect(MadauIGMEffect())
    return model


def _redback(survey, source, rate_class, priors_name, label, *, t0_before=0.0):
    """A redback model with placeholder priors, rate-class redshifts and IGM absorption."""
    from lightcurvelynx.models.redback_models import RedbackWrapperModel

    from crazy_u.rates import redshift_sampler

    radec = _radec(survey, f"{label}_radec")
    parameters = {**_priors(priors_name), "redshift": redshift_sampler(rate_class)}
    model = RedbackWrapperModel(
        source,
        parameters=parameters,
        t0=_t0_sampler(survey, before=t0_before),
        ra=radec.ra,
        dec=radec.dec,
        phase_bounds=(1e-3, None),
        node_label="source",
    )
    return _with_igm(model)


# --------------------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------------------
@register_model("constant", obs_time_window_offset=(-30.0, 30.0))
def constant(survey):
    """Flat-SED constant source: a smoke test for the pipeline, not science."""
    from lightcurvelynx.models.basic_models import ConstantSEDModel

    radec = _radec(survey, "constant_radec")
    return ConstantSEDModel(
        brightness=1e4, t0=_t0_sampler(survey), ra=radec.ra, dec=radec.dec, redshift=0.0, node_label="source"
    )


# --------------------------------------------------------------------------------------
# SNe Ia
# --------------------------------------------------------------------------------------
def _salt3(survey):
    from lightcurvelynx.astro_utils.snia_utils import DistModFromRedshift, X0FromDistMod
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
    from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
    from lightcurvelynx.utils.extrapolate import LinearDecay

    from crazy_u.rates import redshift_sampler

    radec = _radec(survey, "salt3_radec")
    redshift = redshift_sampler("sn_ia")
    x1 = NumpyRandomFunc("normal", loc=0.0, scale=1.0)
    c = NumpyRandomFunc("normal", loc=0.0, scale=0.1)
    x0 = X0FromDistMod(
        distmod=DistModFromRedshift(redshift, H0=67.66, Omega_m=0.30966),  # Planck18, as elsewhere
        x1=x1,
        c=c,
        alpha=0.14,
        beta=3.1,
        m_abs=_prior(SN_IA_ABS_MAG),
        node_label="x0",
    )
    model = SncosmoWrapperModel(
        "salt3",
        t0=_t0_sampler(survey, before=50.0),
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
    return _with_igm(model)


_IA_WINDOW = (-50.0, 150.0)  # observer-frame days around B max


@register_model("sn_ia_salt3", rate_class="sn_ia", obs_time_window_offset=_IA_WINDOW)
def sn_ia_salt3(survey):
    """SN Ia, SALT3 with UV extrapolated below 2000 A rest."""
    return _salt3(survey)


@register_model("sn_ia_salt3_early_uv", rate_class="sn_ia", twin_of="sn_ia_salt3", obs_time_window_offset=_IA_WINDOW)
def sn_ia_salt3_early_uv(survey):
    """* SN Ia, SALT3 +2u at rest -18 to -15 d from B max (about the first 3 d after explosion)."""
    from crazy_u.effects import add_rest_uv_mag_effect

    return add_rest_uv_mag_effect(_salt3(survey), -2.0, uv_phase_start=-18.0, uv_phase_end=-15.0)


@register_model("sn_ia_arnett", rate_class="sn_ia", obs_time_window_offset=(1e-3, 200.0))
def sn_ia_arnett(survey):
    """SN Ia, Arnett model with redback's cutoff blackbody (redback type_1a)."""
    return _redback(survey, "type_1a", "sn_ia", "type_1a", "arnett", t0_before=30.0)


KASEN_COMPANIONS = ("a5e11", "a2e12", "a2e13")  # 2 Msun MS, 6 Msun MS, 1 Msun red giant


@register_model("sn_ia_kasen", rate_class="sn_ia", twin_of="sn_ia_arnett", obs_time_window_offset=(1e-3, 200.0))
def sn_ia_kasen(survey):
    """* SN Ia with ejecta-companion interaction: Kasen (2010) excess on an Arnett SN Ia.

    LightCurveLynx's KasenIaCompanionModel (PR #1038) adds the interaction excess of the
    Kasen (2010) grid (first ~10 d) to a redback Arnett model, so the parent is sn_ia_arnett.
    The companion is drawn uniformly from the three in the grid and the viewing angle
    isotropically (the model's default); the Arnett population follows PRIORS["type_1a"]
    (M_Ni 0.3-0.8 Msun in 1.0-1.4 Msun of ejecta). t0 is the explosion time.
    """
    from astropy.cosmology import Planck18
    from lightcurvelynx.models.kasen_ia_companion import KasenIaCompanionModel
    from lightcurvelynx.models.multi_object_model import RandomMultiObjectModel

    from crazy_u.rates import redshift_sampler

    radec = _radec(survey, "kasen_radec")
    redshift = redshift_sampler("sn_ia")
    t0 = _t0_sampler(survey, before=30.0)
    shared = dict(
        nickel_mass=_prior(("uniform", dict(low=0.3, high=0.8))),
        ejecta_mass=_prior(("uniform", dict(low=1.0, high=1.4))),
        kinetic_energy=_prior(("uniform", dict(low=0.8e51, high=1.5e51))),
    )
    components = [
        _with_igm(
            KasenIaCompanionModel(
                companion, t0=t0, ra=radec.ra, dec=radec.dec, redshift=redshift, cosmology=Planck18,
                node_label=f"kasen_{companion}", **shared,
            )
        )
        for companion in KASEN_COMPANIONS
    ]
    # IGM on each component: see sn_ii.
    return RandomMultiObjectModel(components, ra=radec.ra, dec=radec.dec, t0=t0, redshift=redshift, node_label="source")


# --------------------------------------------------------------------------------------
# SNe II
# --------------------------------------------------------------------------------------
def _sncosmo_template_amplitude(source_name):
    """sncosmo amplitude for a template, given redshift and peak absolute Bessell R (AB) mag."""
    import sncosmo
    from astropy.cosmology import Planck18

    peak_at_unit_amplitude = sncosmo.get_source(source_name).peakmag("bessellr", "ab")

    def amplitude(redshift, abs_mag):
        distmod = Planck18.distmod(redshift).value
        return 10.0 ** (-0.4 * (abs_mag + distmod - peak_at_unit_amplitude))

    return amplitude


@register_model("sn_ii", rate_class="sn_ii", obs_time_window_offset=(-30.0, 250.0))
def sn_ii(survey):
    """SN II, a random V19 (Vincenzi et al. 2019, UV-extended) sncosmo template."""
    from lightcurvelynx.base_models import FunctionNode
    from lightcurvelynx.models.multi_object_model import RandomMultiObjectModel
    from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel

    from crazy_u.rates import redshift_sampler

    radec = _radec(survey, "sn_ii_radec")
    redshift = redshift_sampler("sn_ii")
    t0 = _t0_sampler(survey, before=250.0)
    abs_mag = _prior(SN_II_PEAK_ABS_MAG_R)
    templates = []
    for i, name in enumerate(SN_II_TEMPLATES):
        amplitude = FunctionNode(
            _sncosmo_template_amplitude(name), redshift=redshift, abs_mag=abs_mag, node_label=f"amp_{i}"
        )
        template = SncosmoWrapperModel(
            name, amplitude=amplitude, t0=t0, ra=radec.ra, dec=radec.dec, redshift=redshift,
            node_label=f"template_{i}",
        )
        templates.append(_with_igm(template))
    # Observer-frame effects on a multi-object model act on band fluxes, so the IGM (which
    # needs wavelengths) is added to each component instead.
    return RandomMultiObjectModel(templates, ra=radec.ra, dec=radec.dec, t0=t0, redshift=redshift, node_label="source")


@register_model("sn_ii_shock_cooling", rate_class="sn_ii", twin_of="sn_ii", obs_time_window_offset=(1e-3, 250.0))
def sn_ii_shock_cooling(survey):
    """* SN II with RSG shock cooling (redback Sapir & Waxman + Arnett)."""
    return _redback(
        survey, "shockcooling_sapirwaxman_and_arnett", "sn_ii", "shockcooling_sapirwaxman_and_arnett",
        "shock_cooling", t0_before=30.0,
    )


@register_model("unnova", rate_class="unnova", twin_of="sn_ii", obs_time_window_offset=(1e-3, 400.0))
def unnova(survey):
    """* Failed SN: weak breakout (Piro 2013 scale), -1u at rest 10-365 d."""
    from crazy_u.effects import add_rest_uv_mag_effect

    model = _redback(survey, "shock_cooling", "unnova", "unnova_shock_cooling", "unnova", t0_before=30.0)
    return add_rest_uv_mag_effect(model, 1.0, uv_phase_start=10.0, uv_phase_end=365.0)


# --------------------------------------------------------------------------------------
# LFBOTs
# --------------------------------------------------------------------------------------
def _lfbot(survey, label="lfbot"):
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc  # noqa: F401
    from astropy.cosmology import Planck18

    from crazy_u.lfbot import FixedLFBOTModel
    from crazy_u.rates import redshift_sampler

    radec = _radec(survey, f"{label}_radec")
    model = FixedLFBOTModel(
        t0=_t0_sampler(survey, before=10.0),
        ra=radec.ra,
        dec=radec.dec,
        redshift=redshift_sampler("lfbot"),
        cosmology=Planck18,
        node_label="source",
    )
    return _with_igm(model)


# The LFBOT model is undefined for t <= t0, so windows start just after t0.
@register_model("lfbot", rate_class="lfbot", obs_time_window_offset=(1e-3, 200.0))
def lfbot(survey):
    """LFBOT, Metzger (2022) WR-BH merger model (with the local R^2 flux fix)."""
    return _lfbot(survey)


@register_model("lfbot_minute_flares", rate_class="lfbot", twin_of="lfbot", obs_time_window_offset=(1e-3, 200.0))
def lfbot_minute_flares(survey):
    """* LFBOT with ~10 UV flares of 2-20 min (+4u) within rest 5-100 d (AT2022tsd-like)."""
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

    from crazy_u.effects import add_rest_uv_flares_effect

    seed = NumpyRandomFunc("integers", low=0, high=2**31 - 1)
    return add_rest_uv_flares_effect(_lfbot(survey), -4.0, seed)


@register_model("lfbot_late_plateau", rate_class="lfbot", twin_of="lfbot", obs_time_window_offset=(1e-3, 3000.0))
def lfbot_late_plateau(survey):
    """* LFBOT plus a constant hot UV plateau from rest ~700 d (AT2018cow-like, 714-1474 d)."""
    from astropy.cosmology import Planck18
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
    from lightcurvelynx.models.multi_object_model import AdditiveMultiObjectModel

    from crazy_u.lfbot import FixedLFBOTModel, make_hot_plateau
    from crazy_u.rates import redshift_sampler

    radec = _radec(survey, "lfbot_plateau_radec")
    shared = dict(
        t0=_t0_sampler(survey, before=10.0),
        ra=radec.ra,
        dec=radec.dec,
        redshift=redshift_sampler("lfbot"),
        cosmology=Planck18,
    )
    transient = FixedLFBOTModel(node_label="transient", **shared)
    plateau = make_hot_plateau(
        luminosity=_prior(LFBOT_PLATEAU_LUMINOSITY),
        temperature=NumpyRandomFunc("uniform", low=3e4, high=5e4),
        phase_on=700.0,
        node_label="plateau",
        **shared,
    )
    # IGM on each component: see sn_ii.
    return AdditiveMultiObjectModel([_with_igm(transient), _with_igm(plateau)], node_label="source", **shared)


# --------------------------------------------------------------------------------------
# Stellar flares
# --------------------------------------------------------------------------------------
def _flare(survey, *, temp, radius_rsun, amplitude, distance_pc, label):
    from astropy import units as u
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
    from lightcurvelynx.models.mdwarf_flare_model import MDwarfFlareModel, MDwarfSamplerKowalski2013

    radec = _radec(survey, f"{label}_radec")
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
        t0=_t0_sampler(survey),
        ra=radec.ra,
        dec=radec.dec,
        distance=NumpyRandomFunc("uniform", low=distance_pc[0], high=distance_pc[1]),
        node_label="source",
    )


@register_model("mdwarf_flare", obs_time_window_offset=(-1.0, 1.0), drop_empty_rows=True)
def mdwarf_flare(survey):
    """M-dwarf flare with Kowalski et al. (2013) flare temperature and Balmer jump."""
    return _flare(survey, temp=(2800.0, 3800.0), radius_rsun=(0.1, 0.5), amplitude=(0.3, 1.0),
                  distance_pc=(10.0, 1000.0), label="mdwarf")


@register_model("ldwarf_flare", twin_of="mdwarf_flare", obs_time_window_offset=(-1.0, 1.0), drop_empty_rows=True)
def ldwarf_flare(survey):
    """* L-dwarf flare: cooler, smaller star and a larger amplitude prior."""
    return _flare(survey, temp=(1800.0, 2400.0), radius_rsun=(0.08, 0.12), amplitude=(3.0, 1.5),
                  distance_pc=(5.0, 200.0), label="ldwarf")


# --------------------------------------------------------------------------------------
# TDEs
# --------------------------------------------------------------------------------------
@register_model("tde", rate_class="tde", obs_time_window_offset=(1e-3, 400.0))
def tde(survey):
    """TDE, redback tde_analytical."""
    return _redback(survey, "tde_analytical", "tde", "tde_analytical", "tde", t0_before=60.0)


@register_model("tde_uv", rate_class="tde", twin_of="tde", obs_time_window_offset=(1e-3, 400.0))
def tde_uv(survey):
    """* TDE +1u over the whole flare (rest 0-220 d from disruption, ~ -20 to +200 d from peak)."""
    from crazy_u.effects import add_rest_uv_mag_effect

    model = _redback(survey, "tde_analytical", "tde", "tde_analytical", "tde_uv", t0_before=60.0)
    return add_rest_uv_mag_effect(model, -1.0, uv_phase_start=0.0, uv_phase_end=220.0)


# --------------------------------------------------------------------------------------
# AGN (EzTaoX, not installed yet)
# --------------------------------------------------------------------------------------
@register_model("agn")
def agn(survey):
    """AGN, EzTaoX multiband damped random walk."""
    raise NotImplementedError("agn needs eztaox (and jax); the quasar luminosity function is still open")


@register_model("clagn", twin_of="agn")
def clagn(survey):
    """* Changing-look AGN: +1 mag observer-frame u for 1-3 yr from a random start."""
    raise NotImplementedError("clagn needs eztaox (and jax); use crazy_u.effects.ObsBandStepEffect")


# --------------------------------------------------------------------------------------
# SLSNe (UV-weird by themselves; no twin)
# --------------------------------------------------------------------------------------
@register_model("slsn", rate_class="slsn", is_uv_anomaly=True, obs_time_window_offset=(1e-3, 1000.0))
def slsn(survey):
    """SLSN, redback magnetar model with cutoff blackbody; rest cutoff 2000-4000 A."""
    return _redback(survey, "slsn", "slsn", "slsn", "slsn", t0_before=100.0)
