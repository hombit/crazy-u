"""SED modifications for the "weird in UV" variants of ordinary models."""

import numpy as np
from lightcurvelynx.effects.effect_model import EffectModel

LYMAN_ALPHA_AA = 1215.67
BALMER_LIMIT_AA = 3646.0


class RestUVMagEffect(EffectModel):
    """Change the flux blueward of a rest-frame cutoff (the Balmer limit by default) by delta_mag,
    optionally only during a window of rest-frame phases.

    SED_new = SED_old * 10**(-0.4 * delta_mag) for rest-frame wavelength < cutoff and rest-frame
    phase (days since t0) in [uv_phase_start, uv_phase_end]; unchanged otherwise. Negative
    delta_mag adds UV flux, positive removes it. The factor is a boxcar: constant in
    wavelength below the cutoff and in time inside the window.

    The effect is always defined in the rest frame. LightCurveLynx gives rest-frame effects
    rest-frame wavelengths and times, except for models that redshift internally (e.g. redback
    wrappers, where model.apply_redshift is False): they get observer-frame values, so the
    effect converts them with the object's redshift and t0. Use add_rest_uv_mag_effect(),
    which sets this up from the model.

    Parameters
    ----------
    uv_delta_mag : parameter
        The magnitude change blueward of the cutoff.
    uv_phase_start, uv_phase_end : parameter, optional
        The rest-frame phase window in days relative to t0. Default: always on.
    cutoff : float
        Rest-frame cutoff wavelength in Angstroms, e.g. BALMER_LIMIT_AA (default)
        or LYMAN_ALPHA_AA.
    observer_frame_input : bool
        Whether apply() receives observer-frame wavelengths and times that need converting.

    All three parameters are sampled per object like any other model parameter.
    """

    def __init__(
        self,
        uv_delta_mag,
        *,
        uv_phase_start=-np.inf,
        uv_phase_end=np.inf,
        cutoff=BALMER_LIMIT_AA,
        observer_frame_input=False,
        **kwargs,
    ):
        super().__init__(rest_frame=True, **kwargs)
        self.add_effect_parameter("uv_delta_mag", uv_delta_mag)
        self.add_effect_parameter("uv_phase_start", uv_phase_start)
        self.add_effect_parameter("uv_phase_end", uv_phase_end)
        self.cutoff = cutoff
        self.observer_frame_input = observer_frame_input

    def apply(
        self,
        flux_density,
        times=None,
        wavelengths=None,
        uv_delta_mag=None,
        uv_phase_start=-np.inf,
        uv_phase_end=np.inf,
        redshift=None,
        t0=None,
        **kwargs,
    ):
        if uv_delta_mag is None:
            raise ValueError("uv_delta_mag must be provided")
        scale = 1.0 + (redshift or 0.0) if self.observer_frame_input else 1.0
        in_band = np.asarray(wavelengths, dtype=float) / scale < self.cutoff

        if np.isfinite(uv_phase_start) or np.isfinite(uv_phase_end):
            if t0 is None:
                raise ValueError("t0 is required for a time-limited RestUVMagEffect")
            phases = (np.asarray(times, dtype=float) - t0) / scale
            in_window = (phases >= uv_phase_start) & (phases <= uv_phase_end)
        else:
            in_window = np.ones(flux_density.shape[0], dtype=bool)

        factor = np.where(in_window[:, None] & in_band[None, :], 10.0 ** (-0.4 * uv_delta_mag), 1.0)
        return flux_density * factor  # (T, W)


def add_rest_uv_mag_effect(
    model, uv_delta_mag, *, uv_phase_start=-np.inf, uv_phase_end=np.inf, cutoff=BALMER_LIMIT_AA
):
    """Add a RestUVMagEffect to the model, choosing the input frame from the model."""
    effect = RestUVMagEffect(
        uv_delta_mag,
        uv_phase_start=uv_phase_start,
        uv_phase_end=uv_phase_end,
        cutoff=cutoff,
        observer_frame_input=not getattr(model, "apply_redshift", True),
    )
    model.add_effect(effect)
    return model


# Madau (1995, ApJ 441, 18) line-blanketing coefficients for the Lyman series:
# rest wavelength (Angstrom) and amplitude of tau_eff = A_j * (lambda_obs / lambda_j)**3.46.
_MADAU95_LYMAN_SERIES = ((1215.67, 3.6e-3), (1025.72, 1.7e-3), (972.537, 1.2e-3), (949.743, 9.3e-4))
LYMAN_LIMIT_AA = 911.75


class MadauIGMEffect(EffectModel):
    """Very simple intergalactic absorption, after Madau (1995).

    Lyman-series (Ly alpha to Ly delta) forest blanketing with the mean effective optical
    depths of Madau (1995), plus zero transmission blueward of the Lyman limit (instead of
    Madau's photoelectric term). Mean attenuation only: no sightline-to-sightline scatter.

    Applied in the observer frame, where it is defined, so it is correct for models that
    redshift internally (redback) as well as for those redshifted by LightCurveLynx.
    Uses the model's redshift parameter.
    """

    def __init__(self, **kwargs):
        super().__init__(rest_frame=False, **kwargs)

    @staticmethod
    def transmission(obs_wavelengths, redshift):
        """Mean IGM transmission at the given observer-frame wavelengths (Angstrom)."""
        waves = np.asarray(obs_wavelengths, dtype=float)
        if not redshift or redshift <= 0.0:
            return np.ones_like(waves)
        tau = np.zeros_like(waves)
        for line_wave, amplitude in _MADAU95_LYMAN_SERIES:
            absorbed = waves < line_wave * (1.0 + redshift)
            tau += np.where(absorbed, amplitude * (waves / line_wave) ** 3.46, 0.0)
        trans = np.exp(-tau)
        trans[waves < LYMAN_LIMIT_AA * (1.0 + redshift)] = 0.0
        return trans

    def apply(self, flux_density, times=None, wavelengths=None, redshift=None, **kwargs):
        return flux_density * self.transmission(wavelengths, redshift)


def _rest_phases(times, t0, redshift, observer_frame_input):
    """Rest-frame days since t0 for the times an effect receives."""
    scale = 1.0 + (redshift or 0.0) if observer_frame_input else 1.0
    return (np.asarray(times, dtype=float) - t0) / scale


class RestUVFlaresEffect(EffectModel):
    """Short UV flares: delta_mag blueward of a rest-frame cutoff during several short windows.

    For each object, ``uv_n_flares`` windows are drawn with a generator seeded by the
    sampled ``uv_flare_seed``: start times uniform in rest-frame phase
    [uv_flare_phase_start, uv_flare_phase_end] and durations uniform in
    [uv_flare_duration_min, uv_flare_duration_max] (rest-frame days). Seeding from a sampled
    parameter keeps every evaluation of one object consistent and the run reproducible.
    Same frame handling as RestUVMagEffect; use add_rest_uv_flares_effect().
    """

    def __init__(
        self,
        uv_delta_mag,
        uv_flare_seed,
        *,
        uv_n_flares=10,
        uv_flare_phase_start=5.0,
        uv_flare_phase_end=100.0,
        uv_flare_duration_min=2.0 / 1440,
        uv_flare_duration_max=20.0 / 1440,
        cutoff=BALMER_LIMIT_AA,
        observer_frame_input=False,
        **kwargs,
    ):
        super().__init__(rest_frame=True, **kwargs)
        for name, value in [
            ("uv_delta_mag", uv_delta_mag),
            ("uv_flare_seed", uv_flare_seed),
            ("uv_n_flares", uv_n_flares),
            ("uv_flare_phase_start", uv_flare_phase_start),
            ("uv_flare_phase_end", uv_flare_phase_end),
            ("uv_flare_duration_min", uv_flare_duration_min),
            ("uv_flare_duration_max", uv_flare_duration_max),
        ]:
            self.add_effect_parameter(name, value)
        self.cutoff = cutoff
        self.observer_frame_input = observer_frame_input

    @staticmethod
    def flare_windows(seed, n, phase_start, phase_end, duration_min, duration_max):
        """(starts, ends) of the flare windows in rest-frame days since t0."""
        rng = np.random.default_rng(int(seed))
        starts = rng.uniform(phase_start, phase_end, int(n))
        return starts, starts + rng.uniform(duration_min, duration_max, int(n))

    def apply(
        self,
        flux_density,
        times=None,
        wavelengths=None,
        *,
        uv_delta_mag,
        uv_flare_seed,
        uv_n_flares,
        uv_flare_phase_start,
        uv_flare_phase_end,
        uv_flare_duration_min,
        uv_flare_duration_max,
        redshift=None,
        t0=None,
        **kwargs,
    ):
        scale = 1.0 + (redshift or 0.0) if self.observer_frame_input else 1.0
        in_band = np.asarray(wavelengths, dtype=float) / scale < self.cutoff
        starts, ends = self.flare_windows(
            uv_flare_seed, uv_n_flares, uv_flare_phase_start, uv_flare_phase_end,
            uv_flare_duration_min, uv_flare_duration_max,
        )
        phases = _rest_phases(times, t0, redshift, self.observer_frame_input)
        in_flare = ((phases[:, None] >= starts) & (phases[:, None] <= ends)).any(axis=1)
        factor = np.where(in_flare[:, None] & in_band[None, :], 10.0 ** (-0.4 * uv_delta_mag), 1.0)
        return flux_density * factor


def add_rest_uv_flares_effect(model, uv_delta_mag, uv_flare_seed, *, cutoff=BALMER_LIMIT_AA, **flare_kwargs):
    """Add a RestUVFlaresEffect to the model, choosing the input frame from the model."""
    effect = RestUVFlaresEffect(
        uv_delta_mag,
        uv_flare_seed,
        cutoff=cutoff,
        observer_frame_input=not getattr(model, "apply_redshift", True),
        **flare_kwargs,
    )
    model.add_effect(effect)
    return model


class ObsBandStepEffect(EffectModel):
    """A temporary step in one observer-frame band: band flux * 10**(-0.4 * delta_mag) while
    the observer-frame time is within [step_start, step_start + step_duration] (MJD, days).

    Meant for band-flux models such as EzTaoX AGN (apply_bandflux). For SED models, it applies
    to observer-frame wavelengths inside [band_min_wave, band_max_wave] (default: LSST u).
    """

    def __init__(
        self, step_delta_mag, step_start, step_duration, *, band="u",
        band_min_wave=3200.0, band_max_wave=4000.0, **kwargs,
    ):
        super().__init__(rest_frame=False, **kwargs)
        self.add_effect_parameter("step_delta_mag", step_delta_mag)
        self.add_effect_parameter("step_start", step_start)
        self.add_effect_parameter("step_duration", step_duration)
        self.band = band
        self.band_min_wave = band_min_wave
        self.band_max_wave = band_max_wave

    @staticmethod
    def _active(times, step_start, step_duration):
        times = np.asarray(times, dtype=float)
        return (times >= step_start) & (times <= step_start + step_duration)

    def apply(self, flux_density, times=None, wavelengths=None, *, step_delta_mag, step_start, step_duration, **kwargs):
        waves = np.asarray(wavelengths, dtype=float)
        in_band = (waves >= self.band_min_wave) & (waves <= self.band_max_wave)
        active = self._active(times, step_start, step_duration)
        factor = np.where(active[:, None] & in_band[None, :], 10.0 ** (-0.4 * step_delta_mag), 1.0)
        return flux_density * factor

    def apply_bandflux(self, bandfluxes, *, times=None, filters=None, step_delta_mag, step_start, step_duration, **kwargs):
        active = self._active(times, step_start, step_duration)
        if filters is not None:
            active = active & (np.asarray(filters) == self.band)
        return np.where(active, bandfluxes * 10.0 ** (-0.4 * step_delta_mag), bandfluxes)
