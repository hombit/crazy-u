"""Registry of the simulated models: ordinary populations and their rare twins.

A model is registered as a factory ``factory(survey) -> lightcurvelynx model``. Factories run
inside the worker, so nothing heavy is pickled; they get the SurveyInfo to draw t0 within the
survey span and (RA, Dec) within its footprint. Each registration also records:

* ``twin_of``: the parent model of a twin (a rare population). It sets the twin's default count
  (cli.resolve_counts) and its pairing (simulation.make_chunks); ``is_uv_anomaly``, written to every
  output row, is True for the twins;
* ``simulate_kwargs``: model-specific simulate_lightcurves arguments (time windows).

Counts are not modelled here: they come from the run config.

Population priors (common.PRIORS) are literature-motivated ranges, not fits to observed populations:
the samples are built to compare cadences, not to predict counts.

Sign convention: "+X u" (X mag brighter in the UV) is a magnitude change of -X.
"""

from collections.abc import Callable
from dataclasses import dataclass

import sncosmo


@dataclass(frozen=True)
class ModelSpec:
    factory: Callable
    twin_of: str | None
    simulate_kwargs: dict

    @property
    def is_uv_anomaly(self):
        """Whether the model is a rare population: the twins are."""
        return self.twin_of is not None


MODELS: dict[str, ModelSpec] = {}


def register_model(name, *, twin_of=None, **simulate_kwargs):
    """Decorator registering a model factory; ``twin_of`` names the parent of a twin."""

    def decorator(factory):
        if name in MODELS:
            raise ValueError(f"Model {name!r} is already registered")
        MODELS[name] = ModelSpec(factory=factory, twin_of=twin_of, simulate_kwargs=simulate_kwargs)
        return factory

    return decorator


def prefetch_model_data():
    """Download the model data the models use, once, before workers start: on first use, many
    workers would download the same files at once."""
    for source in ("salt3",) + common.SN_II_TEMPLATES:
        sncosmo.get_source(source)
        print(f"sncosmo {source}: cached")
    print(f"AGN template: {agn.fetch_template()}")


def get_model(name):
    """The registered ModelSpec of a model name."""
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"Unknown model {name!r}, known: {list(MODELS)}") from None


# Importing the families registers their models (after register_model is defined).
from crazy_u.models import agn, common, constant, flares, lfbot, supernovae, tde  # noqa: E402, F401
