"""Running tasks locally (joblib/loky) or distributed (joblib's dask backend, with a local
or dask-jobqueue cluster).

Parallelism is across tasks; each task runs simulate_lightcurves serially. LightCurveLynx
models are not thread-safe, so every dask worker must have exactly one thread: for
dask-jobqueue that means ``cores == processes``.
"""

from contextlib import contextmanager
import logging
import threading
import traceback

from crazy_u.tasks import run_task

logger = logging.getLogger(__name__)


def _safe_run_task(task, overwrite):
    """Run one task, returning (task, path, None) or (task, None, traceback) instead of raising."""
    try:
        return task, run_task(task, overwrite=overwrite), None
    except Exception:
        return task, None, traceback.format_exc()


def _monitor(client, stop, interval):
    """Log the dask cluster's size, worker memory and task counts every interval seconds."""
    while not stop.wait(interval):
        try:
            workers = client.scheduler_info(n_workers=-1)["workers"].values()
        except Exception as err:  # the scheduler may be shutting down
            logger.warning(f"monitor: {err!r}")
            continue
        if not workers:
            logger.info("monitor: 0 workers")
            continue
        mem = sorted(w["metrics"]["memory"] / 1e9 for w in workers)
        limit = min(w["memory_limit"] for w in workers) / 1e9
        executing = sum(w["metrics"].get("task_counts", {}).get("executing", 0) for w in workers)
        hosts = len({w["host"] for w in workers})
        logger.info(
            f"monitor: {len(mem)} workers on {hosts} nodes, {executing} tasks executing; worker RAM GB "
            f"median {mem[len(mem) // 2]:.2f}, max {mem[-1]:.2f}, limit {limit:.2f}"
        )


@contextmanager
def dask_client(cluster="local", cluster_kwargs=None, scale=None, adapt=None, monitor_interval=60,
                allowed_failures=10, wait_for_workers_timeout=6 * 3600):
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
        Passed to cluster.adapt(), e.g. {"minimum_jobs": 0, "maximum_jobs": 50}. With joblib,
        prefer a fixed scale: joblib keeps only a few tasks queued, so adapt does not grow the
        cluster much.
    monitor_interval : float
        Seconds between log lines with the number of workers and nodes and worker memory;
        0 disables them.
    wait_for_workers_timeout : float
        Seconds to wait for the first worker before giving up (Slurm queue time).
    allowed_failures : int
        How many worker deaths (e.g. out of memory, or a Slurm job ending) a task may cause
        before dask gives up on it. Dask's default of 3 is low for many short Slurm jobs.
    """
    import dask
    from dask.distributed import Client

    dask.config.set({"distributed.scheduler.allowed-failures": allowed_failures})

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
        # joblib's dask backend fails if there is no worker within seconds; Slurm worker jobs may
        # wait in the queue much longer, so wait for the first one here.
        logger.info(f"Waiting up to {wait_for_workers_timeout} s for the first worker")
        client.wait_for_workers(1, timeout=wait_for_workers_timeout)
        stop = threading.Event()
        if monitor_interval:
            threading.Thread(target=_monitor, args=(client, stop, monitor_interval), daemon=True).start()
        try:
            yield client
        finally:
            stop.set()


def run_tasks(tasks, *, backend="loky", n_jobs=1, overwrite=False, dask=None):
    """Run all tasks and return (done, failed): lists of (task, path) and (task, traceback).

    Parameters
    ----------
    backend : str
        "sequential", "loky" (local processes) or "dask".
    n_jobs : int
        Number of local processes for loky; ignored for dask, which keeps every worker busy.
    dask : dict, optional
        Keyword arguments for dask_client() when backend == "dask".
    """
    if backend == "sequential":
        results = _collect((_safe_run_task(task, overwrite) for task in tasks), len(tasks))
    elif backend == "loky":
        from joblib import Parallel, delayed, parallel_config

        calls = (delayed(_safe_run_task)(task, overwrite) for task in tasks)
        with parallel_config(backend="loky", n_jobs=n_jobs):
            results = _collect(Parallel(return_as="generator_unordered")(calls), len(tasks))
    elif backend == "dask":
        # All tasks go to the scheduler at once (joblib's dask backend keeps only a few in flight,
        # leaving most Slurm workers idle). A task whose workers keep dying (out of memory, job
        # walltime) fails after allowed_failures retries and is reported like any other failure.
        from dask.distributed import as_completed

        with dask_client(**(dask or {})) as client:
            futures = client.map(_safe_run_task, tasks, overwrite=overwrite, pure=False)
            task_of = dict(zip((f.key for f in futures), tasks))
            del tasks

            def finished():
                for future in as_completed(futures):
                    try:
                        yield future.result()
                    except Exception:
                        yield task_of[future.key], None, traceback.format_exc()
                    future.release()

            results = _collect(finished(), len(futures))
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
    with logging_redirect_tqdm(), tqdm(total=total, unit="task", dynamic_ncols=True, disable=None) as bar:
        for i, result in enumerate(results_iter, 1):
            task, _, error = result
            failed += error is not None
            status = "FAILED" if error else "ok"
            logger.info(f"[{i}/{total}] {task.model} / {task.opsim} / chunk {task.chunk}: {status}")
            if error:
                logger.error(f"{task.model} / {task.opsim} / chunk {task.chunk}:\n{error}")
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
