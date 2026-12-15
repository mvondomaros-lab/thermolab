"""Execute notebooks and report their run time.

    python tools/run_notebooks.py /path/to/solutions [part ...]

The student notebooks contain unfinished exercises and stop at the first one;
run the solved notebooks in ``solutions`` instead (``pixi run test-notebooks``).

Each notebook runs in a process of its own with a time limit, and is tried a
second time if it does not finish: kernels occasionally stall on busy machines.
The error budget of a run goes to a temporary file, never into the user's table.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 1500  # seconds per notebook
CELL_LIMIT = 600  # seconds per cell


def run_one(path: Path) -> int:
    """Execute a single notebook in this process; exit code 0 on success, 2 on a stalled cell."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellTimeoutError

    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook, timeout=CELL_LIMIT, startup_timeout=90, kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )  # fmt: skip
    # With ipykernel 7 the reply to a cell is occasionally lost, most often for
    # cells that create widgets; those finish in a second, so do not wait long.
    client.timeout_func = lambda cell: 30 if "interact" in cell.source else CELL_LIMIT
    try:
        client.execute()
    except CellTimeoutError as error:
        preview = " / ".join(line.strip() for line in str(error).splitlines()[-4:] if line.strip())
        print(f"a cell did not finish: {preview[:200]}")
        return 2
    except Exception as error:  # noqa: BLE001 - the message is the result
        print(str(error).strip().splitlines()[-1][:200])
        return 1
    return 0


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        return run_one(Path(sys.argv[2]))
    folder = (
        ROOT / (sys.argv[1] if len(sys.argv) > 1 else "notebooks")
    ).resolve()  # absolute paths work too
    selected = sys.argv[2:]
    budget = Path(tempfile.mkdtemp(prefix="thermolab-budget-")) / "budget.json"
    environment = {**os.environ, "THERMOLAB_BUDGET": str(budget)}
    failed = 0
    for path in sorted(folder.glob("*.ipynb")):
        if selected and path.stem[:2] not in selected:
            continue
        start = time.time()
        status = "FAILED: no result"
        for _ in range(2):
            try:
                process = subprocess.run(
                    [sys.executable, __file__, "--one", str(path)],
                    capture_output=True,
                    text=True,
                    timeout=LIMIT,
                    env=environment,
                )
            except subprocess.TimeoutExpired:
                status = f"FAILED: no result within {LIMIT} s"
                continue
            if process.returncode == 0:
                status = (
                    "ok"
                    if status == "FAILED: no result"
                    else f"ok at the second attempt ({status[8:]})"
                )
            elif process.returncode == 2:
                status = f"FAILED: {process.stdout.strip().splitlines()[-1]}"
                continue  # a stalled kernel: try once more
            else:
                lines = (
                    process.stdout.strip() or process.stderr.strip() or "unknown error"
                ).splitlines()
                status = f"FAILED: {lines[-1]}"
            break
        failed += not status.startswith("ok")
        print(f"{path.name:32s} {time.time() - start:6.1f} s  {status}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
