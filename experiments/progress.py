"""tqdm progress bars. They go to the real stderr, so they never end up in a run's log.txt,
and they switch off by themselves when stderr is not a terminal (e.g. output piped to a file).
`python main.py --no-progress` turns them off everywhere."""
from __future__ import annotations

import sys

from tqdm import tqdm

ENABLED = True


def bar(iterable=None, desc: str | None = None, total: int | None = None, leave: bool = False, **kwargs):
    """A progress bar over `iterable` (or a manual one with `total`); removed when done by default."""
    return tqdm(iterable, desc=desc, total=total, leave=leave, file=sys.__stderr__, dynamic_ncols=True,
                disable=None if ENABLED else True, **kwargs)
