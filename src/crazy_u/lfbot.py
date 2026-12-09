"""Local fix for the LightCurveLynx LFBOT model.

lightcurvelynx 0.8.3 LFBOTModel.compute_sed scales each blackbody by pi * (R * cm^2) / d^2,
i.e. by R instead of R^2, making LFBOTs ~10^14 times (~36 mag) too faint (peak M ~ +16
instead of ~ -20). This subclass uses R^2. Remove once fixed upstream.

It also fixes the start of the energy ODE: LFBOTModel._fbot_luminosity integrates from the
first requested time with zero thermal energy, so the light curve depended on when the first
observation happened (starting at 10 d instead of 0.01 d made it up to ~6 mag fainter at
20-40 d). Here the integration always starts at _ODE_START_S after t0.
"""

import numpy as np
from astropy import constants as const
from astropy import units as u
from lightcurvelynx.astro_utils.black_body import eval_blackbody_aa_k
from lightcurvelynx.models.lfbot_model import LFBOTModel


_ODE_START_S = 10.0  # rest-frame seconds after t0; the engine output before that is negligible


class FixedLFBOTModel(LFBOTModel):
    def _fbot_luminosity(self, times, state):
        # The parent integrates over [times[0], times[-1]] from zero energy at times[0]: prepend
        # a fixed early start (and append the maximum, in case times are unsorted), then drop them.
        times = np.asarray(times, dtype=float)
        start = 0.5 * min(times.min(), _ODE_START_S)
        grid = np.concatenate([[start], times, [times.max()]])
        radii, lums = super()._fbot_luminosity(grid, state)
        return [r[1:-1] for r in radii], [lum[1:-1] for lum in lums]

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
