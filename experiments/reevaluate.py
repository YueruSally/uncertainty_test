"""Replay final decisions on independent frozen-seed scenarios, P80 only."""
import argparse
import copy
import math
from pathlib import Path
import sys
import numpy as np
from release_common import *
from runtime import evaluator_runtime


def run(dataset, group, out, search_results=None):
    from evaluation_adapter import evaluator, project_scenarios
    from validation_adapter import exact_id, validate_decision
    dataset, out = Path(dataset), Path(out)
    item = next(x for x in read(dataset/'DATASET.json')['groups'] if x['instance'] == group)
    folder = dataset/item['folder']; packet = read(folder/'INPUTS.json')
    require(not out.exists(), 'Use a new reevaluation directory')
    out.mkdir(parents=True)
    write(out/'instance.json', packet['instance'])
    ev = evaluator_runtime()
    er = evaluator(ev, out/'instance.json', packet['source_config'], folder/packet['workbook'], .8)
    if search_results:
        decisions, members, runs = {}, [], []
        for old in packet['runs']:
            base = Path(search_results)/group/(old['method']+'_'+str(old['seed']))
            result = read(base/'RUN_COMPLETE.json'); front = read(base/'final_feasible_nondominated.json')
            require(result['completed'] and result['alpha'] == .8, 'Incomplete replay search')
            for row in front:
                validate_decision(row, packet['instance']); identity = exact_id(row)
                decisions[identity] = dict(row, exact_decision_id=identity)
                members.append(dict(method=old['method'], seed=old['seed'], exact_decision_id=identity))
            runs.append(dict(old, final_solutions=len(front), search_seconds=result['optimisation_seconds'],
                             actual_search_evaluations=result['real_objective_evaluation_count']))
        packet = dict(packet, decisions=[decisions[k] for k in sorted(decisions)], memberships=members, runs=runs)
    values = {}
    is_small = read(dataset/'DATASET.json')['kind'] == 'network' and packet['instance']['network'] == 'small'
    master_er = er
    if is_small:
        pair = packet['instance']['pair_id']
        candidates = [g for g in read(dataset/'DATASET.json')['groups'] if g['network'] == 'large']
        large = next(g for g in candidates if read(dataset/g['folder']/'INPUTS.json')['instance']['pair_id'] == pair)
        large_folder = dataset/large['folder']; lp = read(large_folder/'INPUTS.json')
        write(out/'master_instance.json', lp['instance'])
        master_er = evaluator(ev, out/'master_instance.json', lp['source_config'], large_folder/lp['workbook'], .8)
    for n, tag in zip(SIZES, TAGS):
        # Reset global workbook-dependent maps to this instance before drawing/evaluation.
        if is_small:
            master_er = evaluator(ev, out/'master_instance.json', lp['source_config'], large_folder/lp['workbook'], .8)
        master_er.scenarios(n, packet['seeds'][str(n)])
        scenario = ev.base.ACTIVE_SCENARIO_SET
        if is_small:
            er = evaluator(ev, out/'instance.json', packet['source_config'], folder/packet['workbook'], .8)
            scenario = project_scenarios(np, ev, er, scenario)
        ev.base.ACTIVE_SCENARIO_SET = scenario
        ev.base._PATH_SCENARIO_CACHE = {}
        require(ev.scenario_digest(scenario) == packet['scenarios'][tag]['scenario_digest'], 'Saved scenario digest not reproduced: '+group+'/'+tag)
        q = []
        for i, row in enumerate(packet['decisions']):
            samples, _, feasible, violation = er.evaluate(row)
            require(samples.shape == (3, n) and np.isfinite(samples).all(), 'Invalid realization array')
            q.append(np.partition(samples, math.ceil(.8*n)-1, axis=1)[:, math.ceil(.8*n)-1])
            if i % 100 == 0:
                print('[REPLAY-OOS]', group, tag, i, '/', len(packet['decisions']), flush=True)
        values[tag] = np.asarray(q).reshape(-1, 3)
        if not search_results:
            with np.load(folder/'P80.npz', allow_pickle=False) as old:
                require(np.allclose(values[tag], old[tag], rtol=1e-10, atol=1e-8), 'P80 values did not reproduce')
    write(out/'INPUTS.json', packet)
    with (out/'P80.npz').open('xb') as f:
        np.savez_compressed(f, **values)
    write(out/'COMPLETE.json', dict(completed=True, alpha=.8, ranks=[80, 800, 4000], new_searches=0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--instance', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--search-results', type=Path)
    a = ap.parse_args(); run(a.dataset, a.instance, a.out, a.search_results)
