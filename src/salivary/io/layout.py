# Copyright 2026 Shravan Balaji and Joshua Zhao
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Parse NCDB PUF fixed-width column positions from the SAS INPUT block."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

# SAS INPUT lines look like:  NAME $ start-end
_INPUT_RE = re.compile(r"^([A-Za-z0-9_]+)\s+\$?\s+(\d+)\s*-\s*(\d+)\s*$")


def parse_sas_layout(sas_path: str | Path) -> list[tuple[str, int, int]]:
    """Return [(name, start_0based, end_exclusive), ...] from the SAS INPUT statement."""
    text = Path(sas_path).read_text(encoding="utf-8", errors="replace")
    in_input = False
    cols: list[tuple[str, int, int]] = []
    seen: set[str] = set()

    for raw in text.splitlines():
        line = raw.strip()
        if not in_input:
            if line.upper().startswith("INPUT"):
                in_input = True
                rest = line[5:].strip()
                if not rest:
                    continue
                line = rest
            else:
                continue

        stop_after = line.endswith(";")
        if stop_after:
            line = line[:-1].strip()
            if not line:
                break

        if not line or line.startswith("*") or line.startswith("COMMENT"):
            if stop_after:
                break
            continue

        m = _INPUT_RE.match(line)
        if not m:
            if stop_after:
                break
            continue

        name, start_s, end_s = m.group(1), m.group(2), m.group(3)
        if name in seen:
            raise ValueError(f"Duplicate column in SAS layout: {name}")
        seen.add(name)
        cols.append((name, int(start_s) - 1, int(end_s)))  # SAS is 1-based inclusive

        if stop_after:
            break

    if not cols:
        raise ValueError(f"No INPUT columns parsed from {sas_path}")
    return cols


@lru_cache(maxsize=4)
def cached_layout(sas_path: str) -> tuple[tuple[str, int, int], ...]:
    """Memoized layout parse — the SAS file is ~344 fields and re-read often."""
    return tuple(parse_sas_layout(sas_path))


def pandas_colspecs(
    layout: list[tuple[str, int, int]],
    columns: list[str] | None = None,
) -> tuple[list[tuple[int, int]], list[str]]:
    """Build pandas.read_fwf colspecs/names for selected columns."""
    by_name = {n: (s, e) for n, s, e in layout}
    names = columns if columns is not None else [n for n, _, _ in layout]
    missing = [n for n in names if n not in by_name]
    if missing:
        raise KeyError(f"Columns not in layout: {missing}")
    return [by_name[n] for n in names], names


def available_fields(sas_path: str | Path) -> list[str]:
    """All field names the PUF layout defines."""
    return [n for n, _, _ in cached_layout(str(sas_path))]
