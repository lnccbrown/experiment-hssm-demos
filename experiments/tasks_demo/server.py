"""Multi-app ASGI server for PAAT / PST / Motion Coherence.

Run from the project root:

    uv run python experiments/tasks_demo/server.py

Defaults to PAAT at ``/`` (redirect) and ``/paat``. Switch tasks via the
sidebar dropdown (``/pst``, ``/coherence``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import marimo
from starlette.applications import Starlette
from starlette.responses import RedirectResponse
from starlette.routing import Mount, Route

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.tasks_demo.task_switcher import (
    TASK_PAAT,
    TASKS,
    task_href,
)


def build_app():
    # The mounted notebooks run in threads. Load the simulator once before those
    # threads can enter its mutually importing submodules through different tasks.
    import ssms  # noqa: F401

    builder = marimo.create_asgi_app(quiet=False, include_code=False, token="")
    for _key, _label, notebook, mount in TASKS:
        builder = builder.with_app(
            path=mount,
            root=str(PROJECT_ROOT / notebook),
        )

    marimo_app = builder.build()
    default = f"{task_href(TASK_PAAT)}/"

    async def redirect_home(request):
        del request
        return RedirectResponse(url=default, status_code=307)

    return Starlette(
        routes=[
            Route("/", redirect_home),
            Mount("/", app=marimo_app),
        ]
    )


app = build_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="tasks_demo multi-app server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    import uvicorn

    print(
        f"tasks demo · http://{args.host}:{args.port}/ → PAAT\n"
        f"  PAAT              {task_href('paat')}/\n"
        f"  PST               {task_href('pst')}/\n"
        f"  Motion Coherence  {task_href('coherence')}/"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
