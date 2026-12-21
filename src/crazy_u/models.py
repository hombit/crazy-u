"""Registry of the simulated models: ordinary populations and their rare twins.

A model is registered as a factory ``factory(survey) -> lightcurvelynx model``; the UV changes
of the twins are keyword parameters whose defaults are the values simulated. Factories run
inside the worker, so nothing heavy is pickled; they get the SurveyInfo to draw t0 within the
survey span and (RA, Dec) within its footprint. Each registration also records:

* ``rate_class``: the class in crazy_u.rates whose redshift distribution it uses;
* ``twin_of``: the parent model of a twin (a rare population). It sets the twin's default count
  (cli.resolve_counts) and its pairing (tasks.make_tasks);
* ``is_uv_anomaly``: True for the rare populations (default: for the twins), written to every
  output row;
* ``simulate_kwargs``: model-specific simulate_lightcurves arguments (time windows).

Counts are not modelled here: they come from the run config.

Population priors (PRIORS) are literature-motivated ranges, not fits to observed populations:
the samples are built to compare cadences, not to predict counts.

Sign convention: "+X u" (X mag brighter in the UV) is uv_delta_mag = -X.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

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

    ``twin_of`` names the parent of a twin; ``is_uv_anomaly`` defaults to whether it is one.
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
# Population priors: (distribution, kwargs) for NumpyRandomFunc, or constants.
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
        # Woosley 2013 eject ~1 Msun): peak M ~ -10.5 to -12, so zmax is 0.03 (rates.py).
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
    """t0 (MJD) uniform from `before` days before the first visit to the last visit."""
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

    times = np.asarray(survey.obstable["time"])
    return NumpyRandomFunc("uniform", low=times.min() - before, high=times.max())


def _radec(survey, label):
    from lightcurvelynx.math_nodes.ra_dec_sampler import ObsTableUniformRADECSampler

    return ObsTableUniformRADECSampler(survey.obstable, node_label=label)


def _window(observed_window):
    """An observer-frame wavelength window: "u" for U_ONLY_WINDOW_AA, a (lo, hi) pair, or None."""
    if isinstance(observed_window, str):
        from crazy_u.effects import U_ONLY_WINDOW_AA

        if observed_window != "u":
            raise ValueError(f"unknown observed window {observed_window!r}, only 'u' is defined")
        return U_ONLY_WINDOW_AA
    return None if observed_window is None else tuple(observed_window)


def _with_igm(model):
    from crazy_u.effects import MadauIGMEffect

    model.add_effect(MadauIGMEffect())
    return model


def _redback(survey, *, source, rate_class, label, priors=None, t0_before=0.0, node_label="source"):
    """A redback model (source) with the PRIORS entry priors (default: source), redshifts of
    rate_class, t0 from t0_before days before the survey, and IGM absorption. label prefixes
    the position node's label."""
    from lightcurvelynx.models.redback_models import RedbackWrapperModel

    from crazy_u.rates import redshift_sampler

    radec = _radec(survey, f"{label}_radec")
    parameters = {**_priors(priors or source), "redshift": redshift_sampler(rate_class)}
    model = RedbackWrapperModel(
        source,
        parameters=parameters,
        t0=_t0_sampler(survey, before=t0_before),
        ra=radec.ra,
        dec=radec.dec,
        phase_bounds=(1e-3, None),
        node_label=node_label,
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
    """SALT3 SN Ia with Planck18 distances (Tripp relation): the SN Ia and its twin share it."""
    from astropy.cosmology import Planck18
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
        distmod=DistModFromRedshift(redshift, H0=Planck18.H0.value, Omega_m=Planck18.Om0),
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
def sn_ia_salt3_early_uv(survey, *, uv_delta_mag=-2.0, uv_phase_start=-18.0, uv_phase_end=-15.0,
                         observed_window="u"):
    """SN Ia, SALT3 +2u at rest -18 to -15 d from B max (about the first 3 d after explosion).

    The excess covers the rest-frame wavelengths observed in u only (U_ONLY_WINDOW_AA)."""
    from crazy_u.effects import add_rest_uv_mag_effect

    return add_rest_uv_mag_effect(_salt3(survey), uv_delta_mag, uv_phase_start=uv_phase_start,
                                  uv_phase_end=uv_phase_end, observed_window=_window(observed_window))


@register_model("sn_ia_arnett", rate_class="sn_ia", obs_time_window_offset=(1e-3, 200.0))
def sn_ia_arnett(survey):
    """SN Ia, Arnett model with redback's cutoff blackbody (redback type_1a)."""
    return _redback(survey, source="type_1a", rate_class="sn_ia", label="arnett", t0_before=30.0)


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
    """SN II with RSG shock cooling (redback Sapir & Waxman + Arnett)."""
    return _redback(survey, source="shockcooling_sapirwaxman_and_arnett", rate_class="sn_ii", label="shock_cooling",
                    t0_before=30.0)


@register_model("unnova", rate_class="unnova", twin_of="sn_ii", obs_time_window_offset=(1e-3, 400.0))
def unnova(survey, *, uv_delta_mag=1.0, uv_phase_start=10.0, uv_phase_end=365.0):
    """Failed SN: weak breakout (Piro 2013 scale), -1u at rest 10-365 d."""
    from crazy_u.effects import add_rest_uv_mag_effect

    model = _redback(survey, source="shock_cooling", rate_class="unnova", priors="unnova_shock_cooling",
                     label="unnova", t0_before=30.0)
    return add_rest_uv_mag_effect(model, uv_delta_mag, uv_phase_start=uv_phase_start, uv_phase_end=uv_phase_end)


# --------------------------------------------------------------------------------------
# LFBOTs
# --------------------------------------------------------------------------------------
# The LFBOT model is undefined for t <= t0, so windows start just after t0.
@register_model("lfbot", rate_class="lfbot", obs_time_window_offset=(1e-3, 200.0))
def lfbot(survey):
    """LFBOT, Metzger (2022) WR-BH merger model (crazy_u.lfbot: a faster ODE solve)."""
    from astropy.cosmology import Planck18

    from crazy_u.lfbot import FixedLFBOTModel
    from crazy_u.rates import redshift_sampler

    radec = _radec(survey, "lfbot_radec")
    model = FixedLFBOTModel(
        t0=_t0_sampler(survey, before=10.0),
        ra=radec.ra,
        dec=radec.dec,
        redshift=redshift_sampler("lfbot"),
        cosmology=Planck18,
        node_label="source",
    )
    return _with_igm(model)


# --------------------------------------------------------------------------------------
# Stellar flares
# --------------------------------------------------------------------------------------
def _flare(survey, *, temp, radius_rsun, amplitude, distance_pc, label):
    """A stellar flare (MDwarfFlareModel) on a star with uniform temp (K), radius (Rsun) and
    distance (pc), and a lognormal amplitude (median, sigma of ln)."""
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
    """L-dwarf flare: cooler, smaller star and a larger amplitude prior."""
    return _flare(survey, temp=(1800.0, 2400.0), radius_rsun=(0.08, 0.12), amplitude=(3.0, 1.5),
                  distance_pc=(5.0, 200.0), label="ldwarf")


# --------------------------------------------------------------------------------------
# TDEs
# --------------------------------------------------------------------------------------
_TDE_WINDOW = (1e-3, 400.0)  # observer-frame days after t0 (disruption); redback is undefined before t0


def _tde(survey, label):
    """redback tde_analytical: the TDE and its twin share it."""
    return _redback(survey, source="tde_analytical", rate_class="tde", label=label, t0_before=60.0)


@register_model("tde", rate_class="tde", obs_time_window_offset=_TDE_WINDOW)
def tde(survey):
    """TDE, redback tde_analytical."""
    return _tde(survey, "tde")


@register_model("tde_uv", rate_class="tde", twin_of="tde", obs_time_window_offset=_TDE_WINDOW)
def tde_uv(survey, *, uv_delta_mag=-1.0, uv_phase_start=0.0, uv_phase_end=220.0, observed_window="u"):
    """TDE +1u over the whole flare (rest 0-220 d from disruption, ~ -20 to +200 d from peak).

    The excess covers the rest-frame wavelengths observed in u only (U_ONLY_WINDOW_AA): with a
    fixed rest-frame cutoff (the Balmer limit) it would fall mostly in g at these redshifts."""
    from crazy_u.effects import add_rest_uv_mag_effect

    model = _tde(survey, "tde_uv")
    return add_rest_uv_mag_effect(model, uv_delta_mag, uv_phase_start=uv_phase_start, uv_phase_end=uv_phase_end,
                                  observed_window=_window(observed_window))


# --------------------------------------------------------------------------------------
# AGN: EzTaoX damped random walks on a quasar luminosity function (crazy_u.agn)
# --------------------------------------------------------------------------------------
def _amp_scale(params):
    """EzTaoX per-band log amplitudes, all six bands as given (the default prepends a 0)."""
    import jax.numpy as jnp

    return jnp.atleast_1d(params["log_amp_scale"])


def _agn(survey):
    """EzTaoX damped random walk AGN drawn from crazy_u.agn.population_table: the AGN and the
    changing-look AGN share it."""
    import warnings

    from eztaox.kernels.quasisep import Exp
    from lightcurvelynx.math_nodes.basic_math_node import BasicMathNode
    from lightcurvelynx.math_nodes.given_sampler import TableSampler
    from lightcurvelynx.models.eztaox_models import EzTaoXWrapperModel

    from crazy_u.agn import BANDS, population_table

    table = population_table()
    rows = TableSampler(table.drop(columns="weight"), weights=np.array(table["weight"], dtype=float),
                        node_label="agn_population")  # a copy: TableSampler normalizes it in place
    radec = _radec(survey, "agn_radec")
    log_tau = BasicMathNode("log(tau)", tau=rows.tau_obs, backend="numpy", node_label="agn_log_tau")
    log_sigma = [BasicMathNode("log(sf / sqrt(2.0))", sf=getattr(rows, f"sf_{band}"), backend="numpy",
                               node_label=f"agn_log_sigma_{band}") for band in BANDS]
    with warnings.catch_warnings():
        # The redshift is kept as a parameter for the outputs; its physics is in the baseline magnitudes.
        warnings.filterwarnings("ignore", message=".*does not support redshift.*")
        return EzTaoXWrapperModel(
            Exp(scale=1.0, sigma=1.0),
            log_kernel_param=[log_tau, 0.0],  # (log tau [observer days], log kernel sigma); sigma is per band
            log_amp_scale=log_sigma,
            amp_scale_func=_amp_scale,
            baseline_mags={band: getattr(rows, f"mag_{band}") for band in BANDS},
            band_list=list(BANDS),
            t0=float(np.min(survey.obstable["time"])),
            ra=radec.ra,
            dec=radec.dec,
            redshift=rows.z,
            node_label="source",
        )


@register_model("agn")
def agn(survey):
    """AGN: EzTaoX multiband damped random walk, PD16 luminosity function, MacLeod (2010) DRW
    parameters and composite-quasar colors (crazy_u.agn)."""
    return _agn(survey)


@register_model("clagn", twin_of="agn")
def clagn(survey, *, step_delta_mag=-1.0, duration_min=365.25, duration_max=3 * 365.25):
    """Changing-look AGN: the parent AGN with its observed u flux brighter by -step_delta_mag
    for 1-3 yr (observer frame) from a start uniform over the survey; other bands unchanged."""
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

    from crazy_u.effects import ObsBandStepEffect

    model = _agn(survey)
    times = np.asarray(survey.obstable["time"])
    model.add_effect(ObsBandStepEffect(
        step_delta_mag,
        NumpyRandomFunc("uniform", low=times.min(), high=times.max()),
        NumpyRandomFunc("uniform", low=duration_min, high=duration_max),
        band="u",
    ))
    return model


# --------------------------------------------------------------------------------------
# SLSNe: an ordinary class with a UV twin
# --------------------------------------------------------------------------------------
_SLSN_WINDOW = (1e-3, 1000.0)  # observer-frame days after t0 (explosion)


def _slsn(survey, label):
    """redback slsn: the SLSN and its twin share it."""
    return _redback(survey, source="slsn", rate_class="slsn", label=label, t0_before=100.0)


@register_model("slsn", rate_class="slsn", obs_time_window_offset=_SLSN_WINDOW)
def slsn(survey):
    """SLSN, redback magnetar model with cutoff blackbody; rest cutoff 2000-4000 A."""
    return _slsn(survey, "slsn")


@register_model("slsn_uv", rate_class="slsn", twin_of="slsn", obs_time_window_offset=_SLSN_WINDOW)
def slsn_uv(survey, *, uv_delta_mag=-1.0, uv_phase_start=-np.inf, uv_phase_end=np.inf, observed_window="u"):
    """SLSN with a UV excess in the rest-frame wavelengths observed in u (U_ONLY_WINDOW_AA)."""
    from crazy_u.effects import add_rest_uv_mag_effect

    model = _slsn(survey, "slsn")  # the parent's node labels (as before the twin existed)
    return add_rest_uv_mag_effect(model, uv_delta_mag, uv_phase_start=uv_phase_start, uv_phase_end=uv_phase_end,
                                  observed_window=_window(observed_window))
