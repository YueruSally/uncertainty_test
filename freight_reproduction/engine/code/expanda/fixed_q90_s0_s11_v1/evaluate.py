"""Restore decisions verbatim and evaluate the unchanged CCP evaluator."""
import os
import sys
import time
import json
from pathlib import Path
import numpy as np
from common import (DATA, ENGINE, OBJECTIVES, canonical, digest, read, verify, write)

sys.path.insert(0, str(ENGINE/'support'))
sys.path.insert(0, str(ENGINE))
import baseline_uncertainty as base
from run_ccp_candidate_pool import decision_signature
from run_ev_ccp_oos_pilot import scenario_digest
from transformer_ppo.instance_catalog import read_instance

if Path(base.__file__).resolve() != ENGINE/'baseline_uncertainty.py':
    raise RuntimeError('Wrong evaluator module loaded; frozen engine required')


class Evaluator:
    def __init__(self, entry_path, config):
        self.entry, self.batches = read_instance(entry_path)
        self.uncertainty = config['uncertainty']
        base.BORDER_EVENT_DEFINITIONS = base.load_border_event_definitions(base.DEFAULT_BORDER_EVENT_DATA_FILE)
        (_, _, self.hold, self.proc, self.trans_cost, self.arcs, timetables, _,
         self.wait_cost, self.wait_emission, self.carbon, _, _, self.trans_map,
         border, self.theta, _) = base.load_network_from_extended(str(DATA))
        self.border = (base.load_border_delay_map_from_workbook(DATA,
            include_customs=self.uncertainty['border_include_customs'])
            if self.uncertainty['border_mean_source'] == 'node_border' else border)
        self.tt = base.build_timetable_dict(timetables)
        self.arcs_lookup = base.build_arc_lookup(self.arcs)
        self.paths = {}
        for b in self.batches:
            b.penalty_per_teu_h = base.DEFAULT_LATE_PENALTY_USD_PER_TEU_H
        base.ACTIVE_MUTATION_LOGGER = None
        base.RISK_METRIC = 'ccp'
        base.CONFIDENCE_COST = base.CONFIDENCE_EMISSION = base.CONFIDENCE_TIME = .9

    def scenarios(self, count, seed):
        u = self.uncertainty
        scenario = base.build_scenario_set(self.arcs, self.border, count, seed, stochastic=True,
            border_event_definitions=base.BORDER_EVENT_DEFINITIONS,
            mode_time_cv=u['mode_time_cv'], mode_time_max_factor=u['mode_time_max_factor'],
            border_delay_cv=u['border_delay_cv'], border_delay_max_factor=u['border_delay_max_factor'],
            border_mean_source=u['border_mean_source'])
        base.ACTIVE_SCENARIO_SET = scenario
        base._PATH_SCENARIO_CACHE = {}
        return scenario_digest(scenario)

    def restore(self, row):
        ind = base.Individual()
        for block in row['decision']:
            key = (block['origin'], block['destination'], int(block['batch_id']))
            restored = []
            for a in block['allocations']:
                pk = (tuple(a['nodes']), tuple(a['modes']))
                if pk not in self.paths:
                    path = base.rebuild_path_from_nodes_modes(block['origin'], block['destination'],
                        a['nodes'], a['modes'], self.tt, self.arcs_lookup, allow_road_fallback=False)
                    if path is None or (tuple(path.nodes), tuple(path.modes)) != pk:
                        raise ValueError('Could not restore exact saved path')
                    self.paths[pk] = path
                restored.append(base.PathAllocation(self.paths[pk], float(a['share'])))
            ind.od_allocations[key] = restored
        if decision_signature(ind) != row['decision_fingerprint']:
            raise ValueError('Restored decision changed')
        return ind

    def evaluate(self, row):
        # Bound cache size; eviction changes runtime only, never scenarios.
        if len(base._PATH_SCENARIO_CACHE) > 256:
            base._PATH_SCENARIO_CACHE = {}
        ind = self.restore(row)
        base.evaluate_individual(ind, self.batches, self.arcs, self.tt, self.wait_cost, self.wait_emission,
            node_hold_cost=self.hold, node_proc_cost=self.proc, carbon_tax_map=self.carbon,
            trans_map=self.trans_map, border_delay_map=self.border, theta_rm=self.theta,
            node_trans_cost=self.trans_cost)
        if decision_signature(ind) != row['decision_fingerprint']:
            raise ValueError('Evaluation altered a saved decision')
        samples = np.stack((ind.cost_s, ind.emission_s, ind.makespan_s))
        if not np.isfinite(samples).all():
            raise ValueError('Nonfinite objective realization; no plan will be silently dropped')
        return samples, np.asarray(ind.objectives), bool(ind.feasible), float(ind.normalized_violation)






