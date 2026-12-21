"""AGN population for EzTaoX light curves: luminosity function, colors and variability.

Population: (z, M_g(z=2)) drawn from the PLE+LEDE quasar luminosity function of
Palanque-Delabrouille et al. (2016, A&A 587, A41; Table 4 and Eqs. 6-10) times the comoving
volume element (AGN are persistent sources: no time dilation of a rate, unlike transients), on
a grid, keeping objects with g < G_MAX.
The PLE+LEDE fit quotes M*(0) and Phi*(0): below z_p = 2.2 the break magnitude evolves from
z = 0, M*(z) = M*(0) - 2.5 (k1 z + k2 z^2), which reaches the PLE-only M*(z_p) = -26.7 at z_p,
and Phi* is constant; above z_p, log Phi* and M* evolve from their z_p values (LEDE) and the
bright-end slope alpha with c3. The fit covers 0.68 < z < 4; below 0.68 it is extrapolated.

Colors: the optical-NIR composite quasar spectrum of STScI (Vanden Berk et al. 2001 with
Glikman et al. 2006), redshifted, with mean Madau (1995) IGM absorption (crazy_u.models.effects),
through the LightCurveLynx LSST passbands. Below 1200 A rest the composite already contains
the mean forest absorption of its own high-z quasars, so it is replaced there by a power law
continuum (f_lambda ~ lambda^-1.56, alpha_nu = -0.44, Vanden Berk et al. 2001) before the IGM
is applied. M_g(z=2) is the absolute magnitude in g shifted to z = 2 (Richards et al. 2006);
apparent magnitudes follow from the template: m_b(z) = M_g + DM(z) + A_b(z) - A_g(2).

Variability: a damped random walk (EzTaoX Exp kernel) with the MacLeod et al. (2010, ApJ 721,
1014) Table 1 fits without black-hole mass or redshift terms (D = E = 0, rows 4 and 9):
log SF_inf = -0.618 - 0.479 log(lambda_RF / 4000 A) + 0.090 (M_i + 23) [mag],
log tau = 2.2 + 0.17 log(lambda_RF / 4000 A) - 0.01 (M_i + 23) [rest-frame days],
with M_i the K-corrected i-band absolute magnitude at z = 0 (Schneider et al. 2007), here
M_i(z=0) = M_g(z=2) - 0.255 + 0.596 (an alpha_nu = -0.5 continuum between g and i at z = 2,
and M_i(z=2) = M_i(z=0) - 0.596 of Richards et al. 2006). SF_inf is evaluated at each band's
rest-frame effective wavelength; tau, shared by all bands in EzTaoX, at 4000 A rest. The
kernel sigma of each band is SF_inf / sqrt(2) and tau is stretched by (1 + z) to observer days.
"""

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pooch
from astropy.cosmology import Planck18
from astropy.io import fits
from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.math_nodes.basic_math_node import BasicMathNode
from lightcurvelynx.math_nodes.given_sampler import TableSampler
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

from crazy_u.models import register_model
from crazy_u.models.common import (
    radec_sampler,
    t0_sampler,
)
from crazy_u.models.effects import MadauIGMEffect, ObsBandStepEffect

TEMPLATE_URL = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/grid/comp_qso/optical_nir_qso_sed_001.fits"
TEMPLATE_PATH = Path(__file__).resolve().parents[3] / "data" / "templates" / "optical_nir_qso_sed_001.fits"
TEMPLATE_SHA256 = "3bc056d8cc404d3d257a2fe419ca214464f56f61bc1a44a918b6780e52f45bb2"
BANDS = tuple("ugrizy")

# Palanque-Delabrouille et al. (2016), Table 4, PLE+LEDE.
PD16 = {
    "M_star_0": -22.25,
    "log_phi_star_0": -5.93,
    "alpha": -3.89,
    "beta": -1.47,
    "k1": 1.59,
    "k2": -0.36,
    "c1a": -0.46,
    "c1b": -0.06,
    "c2": -0.14,
    "c3": 0.32,
    "z_p": 2.2,
}
# MacLeod et al. (2010), Table 1, D = E = 0 rows: (A, B, C) of log f = A + B log(lambda/4000) + C (M_i + 23).
MACLEOD10_SF = (-0.618, -0.479, 0.090)
MACLEOD10_TAU = (2.2, 0.17, -0.01)
M_I0_FROM_M_G2 = -0.255 + 0.596

G_MAX = 24.5  # keep AGN brighter than this in g, about a single LSST visit's depth
M_G_RANGE = (-30.0, -20.0)  # M_g(z=2); fainter than -20 is outside the QLF fits (Seyfert regime)
Z_RANGE = (0.1, 3.5)  # above ~3.4 the whole u band is below the Lyman limit
# Grid steps of population_table: fine compared with the magnitude errors and variability amplitudes.
DZ, DM = 0.01, 0.05


def qlf_pd16(m_g, z):
    """PD16 PLE+LEDE comoving density, Mpc^-3 mag^-1, at M_g(z=2) and z (broadcasting)."""
    p = PD16
    m_g, z = np.broadcast_arrays(np.asarray(m_g, float), np.asarray(z, float))
    zp = p["z_p"]
    m_star_zp = p["M_star_0"] - 2.5 * (p["k1"] * zp + p["k2"] * zp**2)
    low = z <= zp
    m_star = np.where(low, p["M_star_0"] - 2.5 * (p["k1"] * z + p["k2"] * z**2), m_star_zp + p["c2"] * (z - zp))
    log_phi = np.where(low, p["log_phi_star_0"], p["log_phi_star_0"] + p["c1a"] * (z - zp) + p["c1b"] * (z - zp) ** 2)
    alpha = np.where(low, p["alpha"], p["alpha"] + p["c3"] * (z - zp))
    beta = p["beta"]
    dm = m_g - m_star
    return 10.0**log_phi / (10.0 ** (0.4 * (alpha + 1) * dm) + 10.0 ** (0.4 * (beta + 1) * dm))


def fetch_template():
    """The composite quasar spectrum, downloaded once and checked against TEMPLATE_SHA256."""
    pooch.retrieve(
        TEMPLATE_URL, known_hash=f"sha256:{TEMPLATE_SHA256}", fname=TEMPLATE_PATH.name, path=TEMPLATE_PATH.parent
    )
    return TEMPLATE_PATH


@lru_cache(maxsize=1)
def template():
    """Rest-frame (wavelength [A], f_lambda) of the composite, with a power-law continuum below 1200 A."""
    with fits.open(fetch_template()) as hdul:
        wave = np.asarray(hdul[1].data["WAVELENGTH"], float)
        flam = np.asarray(hdul[1].data["FLUX"], float)
    norm_window = (wave > 1280.0) & (wave < 1300.0)  # continuum between Lya and the 1400 A blend
    norm = np.median(flam[norm_window]) / 1290.0**-1.56
    wave_blue = np.arange(500.0, wave[0], 1.0)
    flam = np.where(wave < 1200.0, norm * wave**-1.56, flam)
    return np.concatenate([wave_blue, wave]), np.concatenate([norm * wave_blue**-1.56, flam])


@lru_cache(maxsize=1)
def _passbands():
    group = PassbandGroup.from_preset("LSST")
    return {band: group[f"LSST_{band}"] for band in BANDS}


def band_offsets(z):
    """A_b(z) = m_b - DM for the template at redshift z, up to a common constant: (len(z), 6)."""
    wave_rest, flam = template()
    fnu_rest = flam * wave_rest**2  # f_nu up to a constant
    out = np.empty((len(np.atleast_1d(z)), len(BANDS)))
    for i, zi in enumerate(np.atleast_1d(z)):
        for j, band in enumerate(BANDS):
            pb = _passbands()[band]
            fnu = np.interp(pb.waves / (1.0 + zi), wave_rest, fnu_rest, left=0.0, right=fnu_rest[-1])
            fnu = fnu * MadauIGMEffect.transmission(pb.waves, zi)
            bandflux = pb.fluxes_to_bandflux(fnu[None, :])[0]
            out[i, j] = -2.5 * np.log10((1.0 + zi) * bandflux)
    return out


def _effective_wavelengths():
    """Response-weighted mean wavelength of each band, A."""
    out = []
    for pb in _passbands().values():
        wave, response = pb.normalized_system_response[:, 0], pb.normalized_system_response[:, 1]
        out.append(float(np.sum(wave * response) / np.sum(response)))
    return np.array(out)


def variability(m_g2, z):
    """MacLeod (2010) DRW parameters: (tau in observer-frame days, (N, 6) SF_inf in mag)."""
    m_i0 = np.asarray(m_g2, float) + M_I0_FROM_M_G2
    z = np.asarray(z, float)
    lam_rf = _effective_wavelengths()[None, :] / (1.0 + z[:, None])
    a, b, c = MACLEOD10_SF
    sf_inf = 10.0 ** (a + b * np.log10(lam_rf / 4000.0) + c * (m_i0[:, None] + 23.0))
    a, b, c = MACLEOD10_TAU
    tau_rest = 10.0 ** (a + c * (m_i0 + 23.0))  # at 4000 A rest: the B term vanishes
    return tau_rest * (1.0 + z), sf_inf


@lru_cache(maxsize=1)
def population_table():
    """The (z, M_g) grid with its weights (expected numbers of objects per cell, full sky), baseline
    magnitudes and DRW parameters, restricted to g < G_MAX: a pandas DataFrame for TableSampler.

    TableSampler draws rows with these weights; the grid steps are DZ and DM.
    """
    z = np.arange(Z_RANGE[0] + DZ / 2, Z_RANGE[1], DZ)
    m = np.arange(M_G_RANGE[0] + DM / 2, M_G_RANGE[1], DM)
    offsets = band_offsets(z)
    offsets_g2 = band_offsets(np.array([2.0]))[0, BANDS.index("g")]
    distmod = Planck18.distmod(z).value
    dvdz = Planck18.differential_comoving_volume(z).value * 4 * np.pi  # Mpc^3 per unit z, full sky
    zz, mm = np.meshgrid(z, m, indexing="ij")
    weight = qlf_pd16(mm, zz) * dvdz[:, None] * DZ * DM  # objects per cell, full sky
    mags = mm[..., None] + distmod[:, None, None] + offsets[:, None, :] - offsets_g2  # (z, M, band)
    keep = mags[..., BANDS.index("g")] < G_MAX
    tau, sf = variability(mm[keep], zz[keep])
    table = pd.DataFrame({"z": zz[keep], "M_g": mm[keep], "weight": weight[keep], "tau_obs": tau})
    for j, band in enumerate(BANDS):
        table[f"mag_{band}"] = mags[..., j][keep]
        table[f"sf_{band}"] = sf[:, j]
    return table


# --------------------------------------------------------------------------------------
# AGN: EzTaoX damped random walks on a quasar luminosity function (crazy_u.models.agn)
# --------------------------------------------------------------------------------------
def _amp_scale(params):
    """EzTaoX per-band log amplitudes, all six bands as given (the default prepends a 0)."""
    import jax.numpy as jnp  # JAX loads in the worker, after cli sets single-threaded XLA_FLAGS

    return jnp.atleast_1d(params["log_amp_scale"])


@register_model("agn")
def agn(survey):
    """AGN: EzTaoX multiband damped random walk, PD16 luminosity function, MacLeod (2010) DRW
    parameters and composite-quasar colors (crazy_u.models.agn.population_table)."""
    # EzTaoX loads JAX: import it in the worker, after cli sets single-threaded XLA_FLAGS.
    from eztaox.kernels.quasisep import Exp
    from lightcurvelynx.models.eztaox_models import EzTaoXWrapperModel

    table = population_table()
    rows = TableSampler(
        table.drop(columns="weight"), weights=np.array(table["weight"], dtype=float), node_label="agn_population"
    )  # a copy: TableSampler normalizes it in place
    radec = radec_sampler(survey, "agn_radec")
    log_tau = BasicMathNode("log(tau)", tau=rows.tau_obs, backend="numpy", node_label="agn_log_tau")
    log_sigma = [
        BasicMathNode(
            "log(sf / sqrt(2.0))", sf=getattr(rows, f"sf_{band}"), backend="numpy", node_label=f"agn_log_sigma_{band}"
        )
        for band in BANDS
    ]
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


@register_model("clagn", twin_of="agn")
def clagn(survey):
    """Changing-look AGN: the parent AGN with its observed u flux 1 mag brighter for 1-3 yr
    (observer frame) from a start uniform over the survey; other bands unchanged."""
    model = agn(survey)
    duration = NumpyRandomFunc("uniform", low=365.25, high=3 * 365.25)
    model.add_effect(ObsBandStepEffect(-1.0, t0_sampler(survey), duration, band="u"))
    return model
