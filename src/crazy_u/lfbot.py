"""Local fix for the LightCurveLynx LFBOT model.

lightcurvelynx 0.8.3 LFBOTModel.compute_sed scales each blackbody by pi * (R * cm^2) / d^2,
i.e. by R instead of R^2, making LFBOTs ~10^14 times (~36 mag) too faint (peak M ~ +16
instead of ~ -20). This subclass uses R^2. Remove once fixed upstream.

It also fixes the start of the energy ODE: LFBOTModel._fbot_luminosity integrates from the
first requested time with zero thermal energy, so the light curve depended on when the first
observation happened (starting at 10 d instead of 0.01 d made it up to ~6 mag fainter at
20-40 d). Here the integration always starts at _ODE_START_S after t0.

Speed: the parent solves the ODE on every compute_sed call, i.e. once per band, with a
right-hand side that re-reads the graph state and astropy constants at every step (~1 s per
light curve). Here the ODE (same equations, Metzger 2022) is solved once per object on a fixed
time range with plain-float constants, and its dense solution is cached for the other bands.
It agrees with the parent's solution to ~1e-8 (tests/test_models.py).
"""

import numpy as np
from astropy import constants as const
from astropy import units as u
from lightcurvelynx.astro_utils.black_body import eval_blackbody_aa_k
from lightcurvelynx.models.lfbot_model import LFBOTModel


_ODE_START_S = 10.0  # rest-frame seconds after t0; the engine output before that is negligible


_ODE_END_S = 4000.0 * 86400.0  # rest-frame; extended if later times are requested
_CACHE_SIZE = 8

_C = const.c.cgs.value
_G = const.G.cgs.value
_MSUN = const.M_sun.cgs.value
_RSUN = const.R_sun.cgs.value


def _rhs_factory(p):
    """The parent's _rhs/_lum_acc/_lum_shock with all parameter-only terms precomputed."""
    if p["Mfast"] > 1.0:
        raise ValueError("Mfast must be less than or equal to 1 solar mass.")
    vslow, vfast_cgs = p["vslow"], p["vfast"] * _C
    # Outflow diffusion times: tdiff = k / t, with k = M kappa / (4 pi v c).
    k_slow = p["Mslow"] * _MSUN * p["kap_slow"] / (4 * np.pi * vslow * _C)
    k_fast = p["Mfast"] * _MSUN * p["kap_fast"] / (4 * np.pi * vfast_cgs * _C)
    tau_x_coef = p["Mfast"] * _MSUN * 2 * p["kap_fast"] / (4 * np.pi * vfast_cgs**2)  # tauX * t^2
    phi0 = p["phi0"]
    # Accretion luminosity.
    rd0 = 2.6 * p["WR_R"] * _RSUN / 2
    rin = 6 * _G * p["BH_mass"] * _MSUN / _C**2
    t_visc0 = (1 / (p["alpha"] * p["theta0"] ** 2)) * np.sqrt(rd0**3 / (_G * p["BH_mass"] * _MSUN))
    mdot0 = p["WR_mass"] * _MSUN / t_visc0
    lacc_coef = p["eta"] * (mdot0 / 3) * (rin / rd0) ** p["p"] * _C**2
    lacc_pow = -4 * (p["p"] + 1) / 3
    # Shock luminosity.
    a_rlof = 2.6 * p["WR_R"] * _RSUN
    mpre = 0.1 * p["WR_mass"] * _MSUN
    vpre = 0.5 * vslow
    t_run = p["N_orb"] * 2 * np.pi * np.sqrt(a_rlof**3 / (_G * (p["WR_mass"] + p["BH_mass"]) * _MSUN))
    lsh_coef = 0.5 * mpre * vslow**3 / (vpre * t_run)
    lsh_rate = vslow / (vpre * t_run)

    def rhs(lnt, y):
        t = np.exp(lnt)
        e_eq, e_pol = y
        x = max(t, t_visc0) / t_visc0
        l_acc = lacc_coef * x**lacc_pow * np.exp(-(x**0.28))
        l_sh = lsh_coef * np.exp(-lsh_rate * t)
        de_eq = -e_eq / t - e_eq / (k_slow / t + vslow * t / _C) + l_sh
        l_th = ((1 - phi0) * (1 - np.exp(-tau_x_coef / t**2)) + phi0) * l_acc
        de_pol = -e_pol / t - e_pol / (k_fast / t + vfast_cgs * t / _C) + l_th
        return [t * de_eq, t * de_pol]

    return rhs, k_slow, k_fast


class FixedLFBOTModel(LFBOTModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ode_cache = {}

    def _energy_solution(self, params, t_end):
        """Dense (E_eq, E_pol)(ln t) for these parameters, solved once and cached."""
        from scipy.integrate import solve_ivp

        key = tuple(sorted((k, float(v)) for k, v in params.items() if np.isscalar(v)))
        hit = self._ode_cache.get(key)
        if hit is not None and hit[0] >= t_end:
            return hit[1:]
        rhs, k_slow, k_fast = _rhs_factory(params)
        t_end = max(t_end, _ODE_END_S)
        sol = solve_ivp(rhs, [np.log(0.5 * _ODE_START_S), np.log(t_end)], [0.0, 0.0],
                        method="DOP853", rtol=1e-6, atol=1e30, dense_output=True)
        if len(self._ode_cache) >= _CACHE_SIZE:
            self._ode_cache.pop(next(iter(self._ode_cache)))
        self._ode_cache[key] = (t_end, sol.sol, k_slow, k_fast)
        return sol.sol, k_slow, k_fast

    def _fbot_luminosity(self, times, state):
        # Same outputs as the parent, from the cached solution started at _ODE_START_S / 2.
        params = self.get_local_params(state)
        times = np.asarray(times, dtype=float)
        dense, k_slow, k_fast = self._energy_solution(params, times.max())
        e_eq, e_pol = dense(np.log(times))
        r_slow, r_fast = params["vslow"] * times, params["vfast"] * _C * times
        l_slow = e_eq / (k_slow / times + r_slow / _C)
        l_fast = e_pol / (k_fast / times + r_fast / _C)
        return [r_slow, r_fast], [l_slow, l_fast]

    def compute_sed(self, times, wavelengths, graph_state):
        params = self.get_local_params(graph_state)
        seconds = np.asarray(times - params["t0"]) * 86400.0
        if np.any(seconds <= 0.0):
            raise ValueError("The LFBOT model is only defined for times > t0.")

        radii, lums = self._fbot_luminosity(seconds, graph_state)
        distance = params["distance"]
        d_cm = (distance if isinstance(distance, u.Quantity) else distance * u.pc).to_value(u.cm)
        b_unit = (u.erg / u.s / u.cm**2 / u.Hz).to(u.nJy)

        total = np.zeros((len(seconds), len(wavelengths)))
        for radius, lum in zip(radii, lums):
            temps = (lum / (4 * np.pi * radius**2 * const.sigma_sb.cgs.value)) ** 0.25
            for i, temp in enumerate(temps):
                b_nu = eval_blackbody_aa_k(temp, wavelengths)  # erg s^-1 cm^-2 Hz^-1 sr^-1
                total[i] += np.pi * (radius[i] / d_cm) ** 2 * b_nu * b_unit
        return total


def make_hot_plateau(*, luminosity, temperature, phase_on, t0, ra, dec, redshift, cosmology, node_label):
    """A constant hot blackbody of the given bolometric luminosity, on for rest phase >= phase_on.

    Used as an additive component next to an LFBOT for its late UV plateau.
    """
    from lightcurvelynx.models.physical_model import SEDModel

    class _HotPlateau(SEDModel):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.add_parameter("plateau_luminosity", luminosity, description="Bolometric luminosity, erg/s")
            self.add_parameter("plateau_temperature", temperature, description="Blackbody temperature, K")
            self.add_parameter("plateau_phase_on", phase_on, description="Rest-frame days after t0")

        def compute_sed(self, times, wavelengths, graph_state):
            # times are rest-frame here (LightCurveLynx redshifts this model itself).
            params = self.get_local_params(graph_state)
            temp = params["plateau_temperature"]
            lum = params["plateau_luminosity"]
            radius = np.sqrt(lum / (4 * np.pi * const.sigma_sb.cgs.value * temp**4))
            d_cm = (params["distance"] * u.pc).to_value(u.cm)
            b_nu = eval_blackbody_aa_k(temp, wavelengths)
            sed = np.pi * (radius / d_cm) ** 2 * b_nu * (u.erg / u.s / u.cm**2 / u.Hz).to(u.nJy)
            on = (np.asarray(times) - params["t0"]) >= params["plateau_phase_on"]
            return np.where(on[:, None], sed[None, :], 0.0)

    return _HotPlateau(t0=t0, ra=ra, dec=dec, redshift=redshift, cosmology=cosmology, node_label=node_label)
