#!/usr/bin/env python3
"""Pilot: direct-input EV and CCP30/CCP50 optimisation, then common OOS validation."""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np

import baseline_uncertainty as base
from run_ccp_candidate_pool import (
    decision_representation, decision_signature, nondominated_indices,
)


METHODS = ("EV", "CCP30", "CCP50")




def scenario_digest(scenarios: base.ScenarioSet) -> str:
    digest = hashlib.sha256()
    digest.update(f"{scenarios.size}|{scenarios.seed}|{scenarios.stochastic}".encode())
    for collection in (scenarios.travel_multiplier, scenarios.border_delay_h):
        for key in sorted(collection):
            digest.update(json.dumps(key, separators=(",", ":")).encode())
            digest.update(np.asarray(collection[key], dtype="<f8").tobytes())
    return digest.hexdigest()


def candidate_rows(method: str, source_run: str, individuals, config: dict[str, Any]):
    """Deduplicate only exact decisions, retaining equal-objective decisions."""
    rows = []
    seen = set()
    for source_index, ind in enumerate(individuals):
        signature = decision_signature(ind)
        if signature in seen:
            continue
        seen.add(signature)
        rows.append({
            "method": method,
            "source_run": source_run,
            "source_solution_id": f"{source_run}-solution-{source_index:04d}",
            "decision_fingerprint": signature,
            "decision": decision_representation(ind),
            "optimisation_objectives": {
                "cost": float(ind.objectives[0]),
                "emission": float(ind.objectives[1]),
                "makespan": float(ind.objectives[2]),
            },
            "training_feasible": bool(ind.feasible),
            "training_punctuality_diagnostic_min_on_time_probability": (
                float(min(ind.batch_on_time_prob.values()))
                if ind.batch_on_time_prob else None),
            "training_punctuality_diagnostic_batch_on_time_probability": {
                str(k): float(v) for k, v in ind.batch_on_time_prob.items()},
            "training_violation": dict(ind.vio_breakdown),
            "random_seeds": dict(config["seeds"]),
            "configuration": {
                "population": config["population"],
                "generations": config["generations"],
                "alpha": config["alpha"],
            },
            "individual": deepcopy(ind),
        })
    return rows


def json_candidate(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "individual"}










