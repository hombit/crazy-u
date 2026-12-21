"""Tidal disruption events and their UV-bright twin."""

from crazy_u.models import register_model
from crazy_u.models.common import redback_model
from crazy_u.models.effects import U_ONLY_WINDOW_AA, add_rest_uv_mag_effect

# --------------------------------------------------------------------------------------
# TDEs
# --------------------------------------------------------------------------------------
_TDE_WINDOW = (1e-3, 400.0)  # observer-frame days after t0 (disruption); redback is undefined before t0


def _tde(survey, label):
    """redback tde_analytical: the TDE and its twin share it."""
    return redback_model(survey, source="tde_analytical", rate_class="tde", label=label, t0_before=60.0)


@register_model("tde", obs_time_window_offset=_TDE_WINDOW)
def tde(survey):
    """TDE, redback tde_analytical."""
    return _tde(survey, "tde")


@register_model("tde_uv", twin_of="tde", obs_time_window_offset=_TDE_WINDOW)
def tde_uv(survey):
    """TDE +1u over the whole flare (rest 0-220 d from disruption, ~ -20 to +200 d from peak).

    The excess covers the rest-frame wavelengths observed in u only (U_ONLY_WINDOW_AA): with a
    fixed rest-frame cutoff (the Balmer limit) it would fall mostly in g at these redshifts."""
    return add_rest_uv_mag_effect(
        _tde(survey, "tde_uv"), -1.0, uv_phase_start=0.0, uv_phase_end=220.0, observed_window=U_ONLY_WINDOW_AA
    )
