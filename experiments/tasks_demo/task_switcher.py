"""Shared sidebar task switcher for the tasks_demo ASGI server."""

from __future__ import annotations

from pathlib import Path

# Keys used by sidebar_task_header(current=...).
TASK_PAAT = "paat"
TASK_PST = "pst"
TASK_COHERENCE = "coherence"

# (key, label, notebook relative to project root, URL mount on the ASGI server)
TASKS: tuple[tuple[str, str, str, str], ...] = (
    (TASK_PAAT, "PAAT", "experiments/paat_demo/paat_app.py", "/paat"),
    (TASK_PST, "PST", "experiments/pst_demo/pst_app.py", "/pst"),
    (
        TASK_COHERENCE,
        "Motion Coherence",
        "experiments/coherence_demo/ssm_coherence_demo.py",
        "/coherence",
    ),
)

TITLES = {
    TASK_PAAT: "PAAT",
    TASK_PST: "PST",
    TASK_COHERENCE: "Motion Coherence",
}

MOUNTS = {key: mount for key, _label, _notebook, mount in TASKS}


def task_href(key: str) -> str:
    """Path mount for a task on the multi-app ASGI server (e.g. ``/paat``)."""
    if key not in MOUNTS:
        raise ValueError(f"unknown task switcher key: {key!r}")
    return MOUNTS[key]


def notebook_path(key: str) -> str:
    """Project-relative notebook path for a task key."""
    for task_key, _label, notebook, _mount in TASKS:
        if task_key == key:
            return notebook
    raise ValueError(f"unknown task switcher key: {key!r}")


def sidebar_task_header(
    mo,
    *,
    current: str,
    project_root: Path | None = None,  # kept for call-site compatibility
):
    """
    Sidebar title with a disclosure arrow that lists PAAT / PST / Motion Coherence.

    Links target ASGI mounts (``/paat``, ``/pst``, ``/coherence``). Serve with
    ``uv run python experiments/tasks_demo/server.py``.
    """
    del project_root  # unused; mounts are host-absolute paths
    if current not in TITLES:
        raise ValueError(f"unknown task switcher key: {current!r}")

    title = TITLES[current]
    links = []
    for key, label, _notebook, mount in TASKS:
        current_attr = ' aria-current="page"' if key == current else ""
        links.append(
            f'<a class="hssm-task-switcher__option" href="{mount}/"{current_attr}>{label}</a>'
        )

    return mo.Html(
        f"""
<style>
.hssm-task-switcher {{
  margin: 0 0 0.35rem;
  font-family: system-ui, sans-serif;
}}
.hssm-task-switcher details {{
  position: relative;
}}
.hssm-task-switcher summary {{
  list-style: none;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 0.35rem;
  user-select: none;
}}
.hssm-task-switcher summary::-webkit-details-marker {{
  display: none;
}}
.hssm-task-switcher__title {{
  font-size: 1.05rem;
  font-weight: 700;
  line-height: 1.3;
}}
.hssm-task-switcher__chevron {{
  display: inline-block;
  font-size: 1.35rem;
  line-height: 1;
  opacity: 0.85;
  transform: translateY(1px);
}}
.hssm-task-switcher details[open] .hssm-task-switcher__chevron {{
  transform: translateY(1px) rotate(180deg);
}}
.hssm-task-switcher__menu {{
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
  margin-top: 0.45rem;
  padding: 0.35rem;
  border: 1px solid rgba(100, 116, 139, 0.28);
  border-radius: 10px;
  background: rgba(248, 250, 252, 0.95);
}}
.hssm-task-switcher__option {{
  padding: 0.4rem 0.55rem;
  border-radius: 8px;
  color: inherit;
  text-decoration: none;
  font-size: 0.92rem;
}}
.hssm-task-switcher__option:hover {{
  background: rgba(100, 116, 139, 0.12);
}}
.hssm-task-switcher__option[aria-current="page"] {{
  font-weight: 700;
  background: rgba(44, 95, 138, 0.12);
}}
</style>
<div class="hssm-task-switcher">
  <details>
    <summary>
      <span class="hssm-task-switcher__title">{title}</span>
      <span class="hssm-task-switcher__chevron" aria-hidden="true">▾</span>
    </summary>
    <div class="hssm-task-switcher__menu" role="menu">
      {"".join(links)}
    </div>
  </details>
</div>
"""
    )
