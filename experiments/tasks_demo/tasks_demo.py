import marimo

__generated_with = "0.21.1"

# Optional hub notebook. Prefer the multi-app ASGI server for task switching:
#   uv run python experiments/tasks_demo/server.py
# That serves /paat, /pst, /coherence (defaults to PAAT).

app = marimo.App(width="medium", app_title="tasks demo")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo

    _notebook_dir = mo.notebook_dir()
    _start = _notebook_dir.resolve() if _notebook_dir else Path.cwd()
    project_root = next(
        (
            candidate
            for candidate in (_start, *_start.parents)
            if (candidate / "schemas").is_dir() and (candidate / "experiments").is_dir()
        ),
        _start.parents[1],
    )
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return mo, project_root


@app.cell
def _(mo, project_root):
    from experiments.tasks_demo.task_switcher import (
        TASK_PAAT,
        TASKS,
        sidebar_task_header,
        task_href,
    )

    mo.sidebar(
        [
            sidebar_task_header(mo, current=TASK_PAAT, project_root=project_root),
            mo.md(
                "Start the multi-app server so these mounts resolve:\n\n"
                "`uv run python experiments/tasks_demo/server.py`"
            ),
        ],
        footer=mo.md("<small>tasks demo</small>"),
    )

    _links = "\n".join(
        f"- **[{label}]({task_href(key)}/)** — `{notebook}`"
        for key, label, notebook, _mount in TASKS
    )
    return mo.md(
        f"""
## tasks demo

Serve all tasks with path switching:

```bash
uv run python experiments/tasks_demo/server.py
```

Then open:

{_links}

Root URL redirects to **PAAT**.
"""
    )


if __name__ == "__main__":
    app.run()
