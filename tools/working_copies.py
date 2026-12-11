"""Copy the workshop notebooks to ``work/``, where they are yours to edit.

Running this again (``pixi run work``, or the install line) brings updates
without touching your work:

* a notebook you have not changed is replaced by the new version;
* a notebook you have changed stays as it is, and the new version is put next
  to it as ``NAME.new.ipynb``;
* for a fresh copy of a notebook, rename or delete yours and run this again.
"""

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    record_file = work / ".originals.json"
    record = json.loads(record_file.read_text()) if record_file.exists() else {}
    for source in sorted((ROOT / "notebooks").glob("*.ipynb")):
        mine = work / source.name
        current = digest(source)
        if not mine.exists():
            shutil.copy(source, mine)
            print(f"  new:      work/{mine.name}")
        elif record.get(source.name) == current:
            continue  # nothing new for this notebook
        elif digest(mine) in (record.get(source.name), current):
            shutil.copy(source, mine)
            print(f"  updated:  work/{mine.name}")
        else:
            fresh = mine.with_suffix(".new.ipynb")
            shutil.copy(source, fresh)
            print(f"  kept:     work/{mine.name} (yours); the new version is work/{fresh.name}")
        record[source.name] = current
    record_file.write_text(json.dumps(record, indent=1) + "\n")
    print("work/ is up to date")


if __name__ == "__main__":
    main()
