"""Running tasks in this process or in local processes (joblib/loky).

A task is any picklable object with ``label``, ``output_path`` and ``run(overwrite)`` (see
crazy_u.tasks). Parallelism is across tasks; each task runs serially (LightCurveLynx models
are not thread-safe). On a cluster, run one job per node, each with its own OpSims.
"""

import logging
import traceback

logger = logging.getLogger(__name__)


def _safe_run_task(task, overwrite):
    """Run one task, returning (task, path, None) or (task, None, traceback) instead of raising."""
    try:
        return task, task.run(overwrite=overwrite), None
    except Exception:  # noqa: BLE001 - a failed task is reported, not fatal
        return task, None, traceback.format_exc()


def run_tasks(tasks, *, backend="loky", n_jobs=1, overwrite=False):
    """Run all tasks and return (done, failed): lists of (task, path) and (task, traceback).

    backend is "sequential" or "loky" (n_jobs local processes).
    """
    if backend == "sequential":
        results = _collect((_safe_run_task(task, overwrite) for task in tasks), len(tasks))
    elif backend == "loky":
        from joblib import Parallel, delayed, parallel_config

        calls = (delayed(_safe_run_task)(task, overwrite) for task in tasks)
        with parallel_config(backend="loky", n_jobs=n_jobs):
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
    with logging_redirect_tqdm(), tqdm(total=total, unit="task", dynamic_ncols=True, disable=None) as bar:
        for i, result in enumerate(results_iter, 1):
            task, _, error = result
            failed += error is not None
            status = "FAILED" if error else "ok"
            logger.info(f"[{i}/{total}] {task.label}: {status}")
            if error:
                logger.error(f"{task.label}:\n{error}")
            bar.set_postfix_str(task.label + (f", {failed} failed" if failed else ""))
            bar.update()
            results.append(result)
    return results


def _summarize(results):
    done = [(task, path) for task, path, error in results if error is None]
    failed = [(task, error) for task, _, error in results if error is not None]
    for task, error in failed:
        logger.error(f"{task.label} failed:\n{error}")
    return done, failed
