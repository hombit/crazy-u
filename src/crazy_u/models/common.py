"""Population priors and the builders the model families share."""

import numpy as np
from lightcurvelynx.math_nodes.basic_math_node import BasicMathNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.math_nodes.ra_dec_sampler import ObsTableUniformRADECSampler
from lightcurvelynx.models.redback_models import RedbackWrapperModel

from crazy_u.models.effects import MadauIGMEffect
from crazy_u.models.rates import redshift_sampler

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
        # plateau luminosity L(t_0_turn) and derive l0 in priors_for. Optical TDEs: 1e43-1e45 erg/s.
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
def prior_node(value):
    if isinstance(value, tuple):
        dist, kwargs = value
        return NumpyRandomFunc(dist, **kwargs)
    return value


def priors_for(name):
    params = {key: prior_node(value) for key, value in PRIORS[name].items()}
    if "log10_l_turn" in params:
        params["l0"] = BasicMathNode(
            "10.0 ** logl * (tturn * 86400.0) ** (5.0 / 3.0)",
            logl=params.pop("log10_l_turn"),
            tturn=params["t_0_turn"],
            node_label=f"{name}_l0",
        )
    return params


def t0_sampler(survey, before=0.0):
    """t0 (MJD) uniform from `before` days before the first visit to the last visit."""
    times = np.asarray(survey.obstable["time"])
    return NumpyRandomFunc("uniform", low=times.min() - before, high=times.max())


def radec_sampler(survey, label):
    return ObsTableUniformRADECSampler(survey.obstable, node_label=label)


def with_igm(model):
    model.add_effect(MadauIGMEffect())
    return model


def redback_model(survey, *, source, rate_class, label, priors=None, t0_before=0.0):
    """A redback model (source) with the PRIORS entry priors (default: source), redshifts of
    rate_class, t0 from t0_before days before the survey, and IGM absorption. label prefixes
    the position node's label."""

    radec = radec_sampler(survey, f"{label}_radec")
    parameters = priors_for(priors or source) | {"redshift": redshift_sampler(rate_class)}
    model = RedbackWrapperModel(
        source,
        parameters=parameters,
        t0=t0_sampler(survey, before=t0_before),
        ra=radec.ra,
        dec=radec.dec,
        phase_bounds=(1e-3, None),
        node_label="source",
    )
    return with_igm(model)
