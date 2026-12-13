"""Frozen search components, imported without any historical experiment driver."""
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from release_common import read, require

HERE = Path(__file__).resolve().parent
EXP = HERE/'expanda' if (HERE/'expanda').exists() else HERE.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def search_runtime():
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    sys.path.insert(0, str(EXP/'component_joint_b5000_v1'))
    import search_b5000 as p
    sys.path.insert(0, str(EXP/'ppo_joint_b5000_pilot_v2'))
    from policy_pilot import PilotPolicy
    p.PilotPolicy = PilotPolicy
    p.torch.set_num_threads(1)
    return p


def network_hooks(p, entry, profile):
    m = load('release_network_input_cache', EXP/'network_transfer_b5000_v1/inputs.py')
    b = p.base; folder = Path(entry['input_folder'])
    scenarios = m.load_scenarios(b, p.np, folder)
    pathdata, options = read(folder/'PATHS.json'), read(folder/'OPTION_PATH_IDS.json')
    original = {k: getattr(b, k) for k in ('build_path_library', 'build_scenario_set', 'build_reliable_path_options')}
    signature = inspect.signature(original['build_scenario_set'])
    counts = dict(paths=0, scenarios=0, options=0)
    def paths(nodes, regions, arcs, batches, timetable, lookup):
        require([(x.batch_id, x.origin, x.destination, x.quantity, x.ET, x.LT) for x in batches] ==
                [(x['batch_id'], x['origin'], x['destination'], x['quantity'], x['ET'], x['LT']) for x in entry['batches']], 'Cargo differs')
        counts['paths'] += 1
        return m.load_paths(b, pathdata, arcs)
    def draws(*args, **kwargs):
        bound = signature.bind(*args, **kwargs); bound.apply_defaults(); v = bound.arguments
        if not v['stochastic']:
            return original['build_scenario_set'](*args, **kwargs)
        require(v['size'] == 100 and v['seed'] == scenarios.seed
                and all(v[k] == x for k, x in m.scenario_kwargs(profile).items()), 'Optimization sampler differs')
        require({(a.from_node, a.to_node, a.mode) for a in v['arcs']} == set(scenarios.travel_multiplier), 'Arc identity differs')
        counts['scenarios'] += 1
        return scenarios
    def screened(*args, **kwargs):
        result = original['build_reliable_path_options'](*args, **kwargs)
        require({str(k[2]): [x.path.path_id for x in vs] for k, vs in result.items()} == options, 'Feasible paths differ')
        counts['options'] += 1
        return result
    b.build_path_library, b.build_scenario_set, b.build_reliable_path_options = paths, draws, screened
    return original, counts


def evaluator_runtime():
    # Generic module names in frozen code require a separate process from search.
    sys.path.insert(0, str(EXP/'fixed_q90_s0_s11_v1'))
    return load('release_decision_evaluator', EXP/'fixed_q90_s0_s11_v1/evaluate.py')
