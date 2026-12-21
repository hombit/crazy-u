"""A flat-SED constant source: a smoke test for the pipeline."""

from lightcurvelynx.models.basic_models import ConstantSEDModel

from crazy_u.models import register_model
from crazy_u.models.common import radec_sampler, t0_sampler


# --------------------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------------------
@register_model("constant", obs_time_window_offset=(-30.0, 30.0))
def constant(survey):
    """Flat-SED constant source: a smoke test for the pipeline, not science."""
    radec = radec_sampler(survey, "constant_radec")
    return ConstantSEDModel(
        brightness=1e4, t0=t0_sampler(survey), ra=radec.ra, dec=radec.dec, redshift=0.0, node_label="source"
    )
