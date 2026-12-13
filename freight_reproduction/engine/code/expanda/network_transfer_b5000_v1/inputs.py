"""Immutable paired networks, paths and common random realizations; no search."""
import copy
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SEEDS = [993001, 993002, 993003]
BUDGETS = [400, 1000, 5000]
SHARED = 'ICM_SHARED_SUPERVISED'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))




















def load_paths(base, data, arcs):
    lookup = base.build_arc_lookup(arcs); result = {}
    for row in data:
        ps = []
        for raw in row['paths']:
            d = copy.deepcopy(raw); actual = []
            for a in d.pop('arcs'):
                arc = lookup[(a['from_node'], a['to_node'], a['mode'])]
                if asdict(arc) != a:
                    raise ValueError('Cached path uses a changed arc')
                actual.append(arc)
            ps.append(base.Path(arcs=actual, **d))
        result[(row['origin'], row['destination'])] = ps
    return result




def load_scenarios(base, np, root):
    q = read(root/'SCENARIOS.json')
    with np.load(root/'SCENARIOS.npz', allow_pickle=False) as a:
        travel = {tuple(k): a['travel'][i].copy() for i, k in enumerate(q['travel_keys'])}
        border = {tuple(k): a['border'][i].copy() for i, k in enumerate(q['event_keys'])}
    for array in list(travel.values())+list(border.values()):
        array.setflags(write=False)
    return base.ScenarioSet(size=q['size'], seed=q['seed'], stochastic=q['stochastic'],
        travel_multiplier=travel, border_delay_h=border,
        arc_border_event={tuple(k): tuple(v) for k, v in q['arc_border_event']},
        border_event_mean_h={tuple(k): v for k, v in q['event_means']})


def scenario_kwargs(profile):
    return {k: profile[k] for k in ('mode_time_cv', 'mode_time_max_factor', 'border_delay_cv',
                                   'border_delay_max_factor', 'border_mean_source')}




