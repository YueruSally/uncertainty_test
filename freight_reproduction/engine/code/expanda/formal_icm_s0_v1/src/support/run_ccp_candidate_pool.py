#!/usr/bin/env python3
"""Two-stage scenario-Pareto candidate-pool CCP experiment driver.

Stage A optimises independently under each member of one frozen scenario set.
Stages B--E deduplicate decisions, re-evaluate each frozen decision under every
scenario, reduce the marginal objective arrays to EV/CCP values, and rank the
same pool under both reductions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path as FSPath
import random
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

import baseline_uncertainty as base


Objective = Tuple[float, float, float]
SIGNATURE_SHARE_DECIMALS = 12




def decision_signature(ind: base.Individual) -> str:
    """Canonical fingerprint of decision variables, never objective values.

    Allocation blocks and paths are sorted, so representational ordering is
    irrelevant. Shares are rounded to 12 decimal places before hashing: this
    removes binary floating-point noise far below the encoding's meaningful
    precision while preserving genuine allocation differences.
    """
    blocks = []
    for key in sorted(ind.od_allocations):
        allocations = []
        for allocation in ind.od_allocations[key]:
            share = round(float(allocation.share), SIGNATURE_SHARE_DECIMALS)
            if share == 0.0:  # canonicalise negative zero as well
                share = 0.0
            allocations.append((
                tuple(allocation.path.nodes),
                tuple(allocation.path.modes),
                f"{share:.{SIGNATURE_SHARE_DECIMALS}f}",
            ))
        blocks.append((tuple(key), tuple(sorted(allocations))))
    canonical = json.dumps(blocks, ensure_ascii=False, separators=(",", ":"))
    import hashlib
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def decision_representation(ind: base.Individual) -> List[Dict[str, Any]]:
    result = []
    for key in sorted(ind.od_allocations):
        result.append({
            "origin": key[0], "destination": key[1], "batch_id": int(key[2]),
            "allocations": [{
                "share": float(a.share),
                "path_id": int(a.path.path_id),
                "nodes": list(a.path.nodes),
                "modes": list(a.path.modes),
            } for a in ind.od_allocations[key]],
        })
    return result


def nondominated_indices(values: Sequence[Objective]) -> List[List[int]]:
    """Return all Pareto ranks for minimisation objective triples."""
    remaining = set(range(len(values)))
    fronts: List[List[int]] = []
    while remaining:
        front = []
        for i in sorted(remaining):
            dominated = any(
                all(values[j][m] <= values[i][m] for m in range(3))
                and any(values[j][m] < values[i][m] for m in range(3))
                for j in remaining if j != i
            )
            if not dominated:
                front.append(i)
        fronts.append(front)
        remaining.difference_update(front)
    return fronts




















