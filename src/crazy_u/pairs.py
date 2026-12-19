"""Paired detectability test of a UV twin against its parent.

The parent and the twin are simulated with the same parameters (the same random seed for the
parameter draws: redshift, t0, position and physics) on the same visits, but with independent
noise. For every visit, the twin's flux is compared with the parent's:

    pull = (flux_twin - flux_parent) / sqrt(fluxerr_twin**2 + fluxerr_parent**2)

A twin that differs from its parent only in u has grizy pulls consistent with noise
(|pull| > 3 in about 0.27% of the points) and at least some u points with a large |pull|.

Noise: LightCurveLynx's Poisson flux noise, corrected with the uncle-val model by default
(``noise="uncleval"``), or the plain Poisson model (``noise="poisson"``).
"""

import logging

import numpy as np
import pandas as pd

from crazy_u.models import get_model
from crazy_u.opsims import load_survey

logger = logging.getLogger(__name__)

BANDS = tuple("ugrizy")


def simulate_pair(twin, n, *, opsim="baseline_v5.3.7_10yrs", opsim_dir="data/opsim", seed=0, twin_params=None,
                  shared_params=None, noise="uncleval"):
    """Simulate n parent-twin pairs; return (parent, twin) light curves as flat frames with
    columns id, z, mjd, filter, flux, fluxerr, flux_perfect, obs_idx.

    shared_params (e.g. z_max) go to both factories, twin_params to the twin only.
    Both use the twin's observation window. The parameters come from one generator seeded with
    seed; the parent's noise continues that generator and the twin's uses an independent one.
    """
    from lightcurvelynx.simulate import simulate_lightcurves

    spec = get_model(twin)
    if spec.twin_of is None:
        raise ValueError(f"{twin} is not a twin of another model")
    survey = load_survey(opsim, opsim_dir, noise)
    kwargs = {**get_model(spec.twin_of).simulate_kwargs, **spec.simulate_kwargs}
    kwargs.pop("drop_empty_rows", None)  # keep every object, so that the pairs stay aligned

    shared = dict(shared_params or {})
    parent_model = get_model(spec.twin_of).factory(survey, **shared)
    twin_model = spec.factory(survey, **shared, **(twin_params or {}))
    parent = simulate_lightcurves(parent_model, n, survey, rng=np.random.default_rng(seed), progress_bar=False,
                                  **kwargs)
    state = twin_model.sample_parameters(num_samples=n, rng_info=np.random.default_rng(seed))
    twin_lc = simulate_lightcurves(twin_model, n, survey, rng=np.random.default_rng([seed, 1]), progress_bar=False,
                                   graph_state=state, **kwargs)
    for name in ("ra", "dec", "t0", "z"):
        if not np.allclose(np.asarray(parent[name], float), np.asarray(twin_lc[name], float), equal_nan=True):
            raise RuntimeError(f"{spec.twin_of} and {twin} drew different {name}: they are not a pair")
    return _flat(parent), _flat(twin_lc)


def _flat(frame):
    columns = ["mjd", "filter", "flux", "fluxerr", "flux_perfect", "obs_idx"]
    flat = frame["lightcurve"].nest.to_flat(columns=columns)
    flat["id"] = frame.loc[flat.index, "id"].to_numpy()
    flat["z"] = frame.loc[flat.index, "z"].to_numpy()
    return flat.reset_index(drop=True)


def pulls(parent, twin):
    """Per-visit comparison of twin and parent: their fluxes, errors and the pull."""
    keys = ["id", "obs_idx"]
    merged = parent.merge(twin, on=keys, suffixes=("_parent", "_twin"))
    merged = merged.dropna(subset=["flux_parent", "flux_twin", "fluxerr_parent", "fluxerr_twin"])
    error = np.hypot(merged["fluxerr_parent"], merged["fluxerr_twin"])
    merged["pull"] = (merged["flux_twin"] - merged["flux_parent"]) / error
    merged["pull_perfect"] = (merged["flux_perfect_twin"] - merged["flux_perfect_parent"]) / error
    merged["band"] = merged["filter_parent"]
    return merged[["id", "obs_idx", "z_parent", "band", "mjd_parent", "flux_parent", "flux_twin", "fluxerr_parent",
                   "fluxerr_twin", "pull", "pull_perfect"]].rename(columns={"z_parent": "z", "mjd_parent": "mjd"})


def summarize(visits, *, u_threshold=5.0, other_threshold=3.0):
    """Per-object and overall summaries of a pulls() table.

    Per object: the number of u visits and of those with |pull| > u_threshold, the number of
    grizy visits and of those with |pull| > other_threshold, and the largest grizy |pull|.
    Overall: the fractions of twins with at least 1 and 2 significant u visits, and the
    fraction of grizy visits above other_threshold (0.27% expected from noise at 3 sigma).
    """
    is_u = visits["band"] == "u"
    abs_pull = visits["pull"].abs()
    per_object = pd.DataFrame({
        "z": visits.groupby("id")["z"].first(),
        "n_u": is_u.groupby(visits["id"]).sum(),
        "n_u_significant": (is_u & (abs_pull > u_threshold)).groupby(visits["id"]).sum(),
        "n_other": (~is_u).groupby(visits["id"]).sum(),
        "n_other_significant": (~is_u & (abs_pull > other_threshold)).groupby(visits["id"]).sum(),
        "max_other_pull": abs_pull.where(~is_u).groupby(visits["id"]).max(),
    })
    overall = {
        "n_objects": len(per_object),
        "frac_with_u_visits": float((per_object["n_u"] > 0).mean()),
        "frac_ge1_u_significant": float((per_object["n_u_significant"] >= 1).mean()),
        "frac_ge2_u_significant": float((per_object["n_u_significant"] >= 2).mean()),
        "frac_other_visits_significant": float((~is_u & (abs_pull > other_threshold)).sum() / max((~is_u).sum(), 1)),
        "frac_objects_other_above_5": float((per_object["max_other_pull"] > 5.0).mean()),
    }
    return per_object, overall


def run_pair_test(twin, n, *, opsim="baseline_v5.3.7_10yrs", opsim_dir="data/opsim", seed=0, twin_params=None,
                  shared_params=None, noise="uncleval", u_threshold=5.0, other_threshold=3.0):
    """simulate_pair, pulls and summarize in one call: returns (visits, per_object, overall)."""
    parent, twin_lc = simulate_pair(twin, n, opsim=opsim, opsim_dir=opsim_dir, seed=seed, twin_params=twin_params,
                                    shared_params=shared_params, noise=noise)
    visits = pulls(parent, twin_lc)
    per_object, overall = summarize(visits, u_threshold=u_threshold, other_threshold=other_threshold)
    overall = {"twin": twin, "params": dict(twin_params or {}), "shared": dict(shared_params or {}), "noise": noise,
               "opsim": opsim, **overall}
    return visits, per_object, overall
