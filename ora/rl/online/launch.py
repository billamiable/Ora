"""Keep Python's resource tracker outside the SGLang engine's process tree."""

import multiprocessing


def _worker():
    import os

    if os.getenv("ORA_RL_POOL"):
        from .pool import main
    else:
        from .fast import main

    main()


def main():
    # Engine.shutdown() kills all of its descendants, including a tracker started
    # in the worker. With spawn the supervisor owns the shared tracker instead.
    process = multiprocessing.get_context("spawn").Process(target=_worker)
    process.start()
    process.join()
    raise SystemExit(process.exitcode)


if __name__ == "__main__":
    main()
