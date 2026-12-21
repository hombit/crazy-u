import numpy as np
import pytest
from lightcurvelynx.models.basic_models import ConstantSEDModel

from crazy_u.effects import (
    BALMER_LIMIT_AA,
    LYMAN_ALPHA_AA,
    U_ONLY_WINDOW_AA,
    RestUVMagEffect,
    add_rest_uv_mag_effect,
)


def test_apply_rest_and_observed_frames():
    flux = np.ones((2, 3))
    waves = np.array([1000.0, 3000.0, 4000.0])

    rest = RestUVMagEffect(-1.0, cutoff=LYMAN_ALPHA_AA)
    out = rest.apply(flux, wavelengths=waves, uv_delta_mag=-1.0, redshift=2.0)
    np.testing.assert_allclose(out, [[10**0.4, 1, 1]] * 2)

    # z=2: 3000 A observed is 1000 A rest (changed), 4000 A observed is 1333 A rest (not).
    obs = RestUVMagEffect(-1.0, cutoff=LYMAN_ALPHA_AA, observer_frame_input=True)
    out = obs.apply(flux, wavelengths=waves, uv_delta_mag=-1.0, redshift=2.0)
    np.testing.assert_allclose(out, [[10**0.4, 10**0.4, 1]] * 2)


@pytest.mark.parametrize("delta_mag", [-1.5, 2.0])
def test_redshifted_native_model(delta_mag):
    """For a model redshifted by LightCurveLynx, the cutoff lands at (1+z) Lyman alpha observed."""
    z = 2.0
    kwargs = dict(brightness=100.0, t0=0.0, ra=0.0, dec=0.0, redshift=z, node_label="src")
    plain = ConstantSEDModel(**kwargs)
    modified = add_rest_uv_mag_effect(ConstantSEDModel(**kwargs), delta_mag, cutoff=LYMAN_ALPHA_AA)

    edge = (1 + z) * LYMAN_ALPHA_AA
    waves = np.array([edge - 100.0, edge + 100.0])
    times = np.array([1.0, 2.0])
    ratio = modified.evaluate_sed(times, waves) / plain.evaluate_sed(times, waves)
    np.testing.assert_allclose(ratio, [[10 ** (-0.4 * delta_mag), 1.0]] * 2)


def test_madau_igm():
    from crazy_u.effects import LYMAN_LIMIT_AA, MadauIGMEffect

    z = 3.0
    waves = np.array([LYMAN_LIMIT_AA * (1 + z) - 10, 4200.0, 1300.0 * (1 + z), 6000.0])
    trans = MadauIGMEffect.transmission(waves, z)
    assert trans[0] == 0.0  # below the Lyman limit
    # Ly alpha forest only at 4200 A (above (1+z) Ly beta = 4103 A)
    np.testing.assert_allclose(trans[1], np.exp(-0.0036 * (4200 / 1215.67) ** 3.46))
    np.testing.assert_allclose(trans[2:], 1.0)  # redward of (1+z) Ly alpha
    np.testing.assert_allclose(MadauIGMEffect.transmission(waves, 0.0), 1.0)

    # On a model redshifted by LightCurveLynx, applied in the observer frame.
    kwargs = dict(brightness=100.0, t0=0.0, ra=0.0, dec=0.0, redshift=z, node_label="src")
    plain = ConstantSEDModel(**kwargs)
    absorbed = ConstantSEDModel(**kwargs)
    absorbed.add_effect(MadauIGMEffect())
    times = np.array([1.0])
    ratio = absorbed.evaluate_sed(times, waves) / plain.evaluate_sed(times, waves)
    np.testing.assert_allclose(ratio[0], trans)


def test_phase_window():
    flux = np.ones((4, 2))
    waves = np.array([3000.0, 6000.0])  # observed; z=2 -> 1000 and 2000 A rest
    t0, z = 100.0, 2.0
    times = t0 + (1 + z) * np.array([-1.0, 0.5, 2.0, 5.0])  # rest phases -1, 0.5, 2, 5
    effect = RestUVMagEffect(-1.0, cutoff=LYMAN_ALPHA_AA, observer_frame_input=True)
    out = effect.apply(
        flux,
        times=times,
        wavelengths=waves,
        uv_delta_mag=-1.0,
        uv_phase_start=0.0,
        uv_phase_end=2.0,
        redshift=z,
        t0=t0,
    )
    boost = 10**0.4
    np.testing.assert_allclose(out, [[1, 1], [boost, 1], [boost, 1], [1, 1]])


def test_phase_window_native_model():
    """On a LightCurveLynx-redshifted model the window is in rest-frame days: (1+z) longer observed."""
    z = 1.0
    kwargs = dict(brightness=100.0, t0=0.0, ra=0.0, dec=0.0, redshift=z, node_label="src")
    plain = ConstantSEDModel(**kwargs)
    modified = add_rest_uv_mag_effect(
        ConstantSEDModel(**kwargs), -2.0, uv_phase_start=0.0, uv_phase_end=3.0, cutoff=LYMAN_ALPHA_AA
    )
    times = np.array([-1.0, 1.0, 5.0, 7.0])  # observed; rest phases -0.5, 0.5, 2.5, 3.5
    waves = np.array([2000.0])  # 1000 A rest
    ratio = modified.evaluate_sed(times, waves) / plain.evaluate_sed(times, waves)
    np.testing.assert_allclose(ratio[:, 0], [1, 10**0.8, 10**0.8, 1])


def test_redback_model_observer_frame_input():
    """Redback redshifts internally, so the effect converts observed wavelengths and times itself."""
    from lightcurvelynx.models.redback_models import RedbackWrapperModel

    z, t0 = 1.0, 60000.0

    def make():
        return RedbackWrapperModel(
            "arnett",
            parameters={
                "f_nickel": 0.1,
                "mej": 5.0,
                "vej": 1e4,
                "kappa": 0.1,
                "kappa_gamma": 10.0,
                "temperature_floor": 3000.0,
                "redshift": z,
            },
            t0=t0,
            ra=0.0,
            dec=0.0,
            phase_bounds=(1e-3, None),
            node_label="source",
        )

    plain = make()
    modified = add_rest_uv_mag_effect(make(), -1.0, uv_phase_start=2.0, uv_phase_end=10.0, cutoff=LYMAN_ALPHA_AA)
    assert modified.apply_redshift is False

    edge = (1 + z) * LYMAN_ALPHA_AA  # 2431 A observed
    waves = np.array([edge - 200.0, edge + 200.0])
    times = t0 + (1 + z) * np.array([1.0, 5.0, 20.0])  # rest phases 1, 5, 20 days
    ratio = modified.evaluate_sed(times, waves) / plain.evaluate_sed(times, waves)
    np.testing.assert_allclose(ratio, [[1, 1], [10**0.4, 1], [1, 1]], rtol=1e-6)


def test_default_cutoff_is_balmer():
    z = 0.2
    kwargs = dict(brightness=100.0, t0=0.0, ra=0.0, dec=0.0, redshift=z, node_label="src")
    plain = ConstantSEDModel(**kwargs)
    modified = add_rest_uv_mag_effect(ConstantSEDModel(**kwargs), -1.0)
    edge = (1 + z) * BALMER_LIMIT_AA  # 4375 A observed
    waves = np.array([3700.0, edge - 50.0, edge + 50.0])
    ratio = modified.evaluate_sed(np.array([1.0]), waves) / plain.evaluate_sed(np.array([1.0]), waves)
    np.testing.assert_allclose(ratio[0], [10**0.4, 10**0.4, 1.0])


def test_band_step():
    from crazy_u.effects import ObsBandStepEffect

    effect = ObsBandStepEffect(-1.0, 100.0, 50.0)
    times = np.array([90.0, 120.0, 120.0, 200.0])
    filters = np.array(["u", "u", "g", "u"])
    out = effect.apply_bandflux(
        np.ones(4), times=times, filters=filters, step_delta_mag=-1.0, step_start=100.0, step_duration=50.0
    )
    np.testing.assert_allclose(out, [1.0, 10**0.4, 1.0, 1.0])


@pytest.mark.parametrize("z", [0.05, 0.44, 1.0])
def test_observed_window_stays_in_u(z):
    """With observed_window the change covers exactly the observed u-only wavelengths, at any z,
    for models redshifted by LightCurveLynx (rest-frame input)."""
    kwargs = dict(brightness=100.0, t0=0.0, ra=0.0, dec=0.0, redshift=z, node_label="src")
    plain = ConstantSEDModel(**kwargs)
    modified = add_rest_uv_mag_effect(ConstantSEDModel(**kwargs), -2.0, observed_window=U_ONLY_WINDOW_AA)
    lo, hi = U_ONLY_WINDOW_AA
    waves = np.array([lo - 50.0, lo + 50.0, hi - 50.0, hi + 50.0, 4770.0])
    ratio = modified.evaluate_sed(np.array([1.0]), waves) / plain.evaluate_sed(np.array([1.0]), waves)
    np.testing.assert_allclose(ratio[0], [1.0, 10**0.8, 10**0.8, 1.0, 1.0])


def test_observed_window_observer_frame_input():
    effect = RestUVMagEffect(-1.0, observed_window=U_ONLY_WINDOW_AA, observer_frame_input=True)
    waves = np.array([3000.0, 3500.0, 4500.0])
    out = effect.apply(np.ones((1, 3)), wavelengths=waves, uv_delta_mag=-1.0, redshift=0.5)
    np.testing.assert_allclose(out, [[1.0, 10**0.4, 1.0]])
