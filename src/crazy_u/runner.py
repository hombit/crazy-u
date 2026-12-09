"""Running tasks locally (joblib/loky) or distributed (joblib's dask backend, with a local
or dask-jobqueue cluster).

Parallelism is across tasks; each task runs simulate_lightcurves serially. LightCurveLynx
models are not thread-safe, so every dask worker must have exactly one thread: for
dask-jobqueue that means ``cores == processes``.
"""

from contextlib import contextmanager
import logging
import traceback

from crazy_u.tasks import run_task

logger = logging.getLogger(__name__)


def _safe_run_task(task, overwrite):
    """Run one task, returning (task, path, None) or (task, None, traceback) instead of raising."""
    try:
        return task, run_task(task, overwrite=overwrite), None
    except Exception:
        return task, None, traceback.format_exc()


@contextmanager
def dask_client(cluster="local", cluster_kwargs=None, scale=None, adapt=None):
    """A dask Client for a LocalCluster or any dask-jobqueue cluster class.

    Parameters
    ----------
    cluster : str
        "local", or a dask_jobqueue class name such as "SLURMCluster" or "PBSCluster".
    cluster_kwargs : dict
        Passed to the cluster constructor (queue, account, cores, processes, memory,
        walltime, job_script_prologue, ...).
    scale : dict, optional
        Passed to cluster.scale(), e.g. {"jobs": 10}.
    adapt : dict, optional
        Passed to cluster.adapt(), e.g. {"minimum_jobs": 0, "maximum_jobs": 50}.
    """
    from dask.distributed import Client

    cluster_kwargs = dict(cluster_kwargs or {})
    if cluster == "local":
        from dask.distributed import LocalCluster

        cluster_kwargs.setdefault("threads_per_worker", 1)
        if cluster_kwargs["threads_per_worker"] != 1:
            raise ValueError("LightCurveLynx needs threads_per_worker=1")
        cluster_obj = LocalCluster(**cluster_kwargs)
    else:
        import dask_jobqueue

        cores = cluster_kwargs.get("cores")
        cluster_kwargs.setdefault("processes", cores)
        if cores is None or cluster_kwargs["processes"] != cores:
            raise ValueError("LightCurveLynx needs one thread per worker: set cores == processes")
        cluster_obj = getattr(dask_jobqueue, cluster)(**cluster_kwargs)
        logger.info("Job script:\n%s", cluster_obj.job_script())
        if adapt is not None:
            cluster_obj.adapt(**adapt)
        else:
            cluster_obj.scale(**(scale or {"jobs": 1}))

    with cluster_obj, Client(cluster_obj) as client:
        logger.info("Dask dashboard: %s", client.dashboard_link)
        yield client


def run_tasks(tasks, *, backend="loky", n_jobs=1, overwrite=False, dask=None):
    """Run all tasks and return (done, failed): lists of (task, path) and (task, traceback).

    Parameters
    ----------
    backend : str
        "sequential", "loky" (local processes) or "dask".
    n_jobs : int
        Number of local processes for loky; for dask it is the number of tasks in flight
        (-1: as many as the cluster has workers).
    dask : dict, optional
        Keyword arguments for dask_client() when backend == "dask".
    """
    from joblib import Parallel, delayed, parallel_config

    if backend == "sequential":
        results = _collect((_safe_run_task(task, overwrite) for task in tasks), len(tasks))
        return _summarize(results)

    calls = (delayed(_safe_run_task)(task, overwrite) for task in tasks)
    if backend == "loky":
        with parallel_config(backend="loky", n_jobs=n_jobs):
            results = _collect(Parallel(return_as="generator_unordered")(calls), len(tasks))
    elif backend == "dask":
        with dask_client(**(dask or {})), parallel_config(backend="dask", n_jobs=n_jobs):
            results = _collect(Parallel(return_as="generator_unordered")(calls), len(tasks))
    else:
        raise ValueError(f"Unknown backend {backend!r}")
    return _summarize(results)


def _collect(results_iter, total):
    """Gather results as they finish, with a progress bar (ETA, failures) on stderr.

    Each finished task is also logged, so a log file shows progress without the bar.
    """
    from tqdm import tqdm
    from tqdm.contrib.logging import logging_redirect_tqdm

    results = []
    failed = 0
    with logging_redirect_tqdm(), tqdm(total=total, unit="task", dynamic_ncols=True) as bar:
        for i, result in enumerate(results_iter, 1):
            task, _, error = result
            failed += error is not None
            status = "FAILED" if error else "ok"
            logger.info(f"[{i}/{total}] {task.model} / {task.opsim} / chunk {task.chunk}: {status}")
            bar.set_postfix_str(f"{task.model} / {task.opsim}" + (f", {failed} failed" if failed else ""))
            bar.update()
            results.append(result)
    return results


def _summarize(results):
    done = [(task, path) for task, path, error in results if error is None]
    failed = [(task, error) for task, _, error in results if error is not None]
    for task, error in failed:
        logger.error(f"{task.model} / {task.opsim} / chunk {task.chunk} failed:\n{error}")
    return done, failed
