"""Explicit replay of frozen P80 searches; never invoked by the package builder."""
import argparse
import copy
from pathlib import Path
import time
import sys
from release_common import *
from runtime import EXP, search_runtime, network_hooks, load


def run(task_file, output):
    task_file, output = Path(task_file), Path(output)
    require(not output.exists(), 'New output required')
    task = read(task_file)
    code = Path(__file__).resolve().parent
    dataset = code/'inputs'/task['dataset']
    folder = dataset/task['group_folder']
    packet = read(folder/'INPUTS.json')
    config = read(code/'REPRODUCE.json')
    settings = copy.deepcopy(config[task['dataset']]['settings'])
    require(settings['confidence'] == .8, 'Release default must be P80')
    settings['milestones'] = [5000]
    p = search_runtime(); base = p.base
    arm = task['method']; policy = None
    if arm in (SHARED, 'ICM_SHARED_ZERO_THRESHOLD', 'ICM_TERMINAL_PPO', 'ICM_INDEPENDENT') or arm.endswith('_LEARN'):
        key = 'ppo' if arm == 'ICM_TERMINAL_PPO' else 'independent' if arm.endswith('_LEARN') or arm == 'ICM_INDEPENDENT' else 'shared'
        model = code/config['models'][key]
        require((model/'BUNDLE.json').exists(), 'Model omitted from package; restore it using README')
        if key == 'ppo': policy = p.PilotPolicy(model, sample=False)
        elif key == 'independent': policy = p.IndependentPolicy(model)
        else: policy = p.SharedPolicy(model)
        require(policy.bundle['settings']['confidence'] == .8, 'Model is not P80')
        if arm == 'ICM_SHARED_ZERO_THRESHOLD':
            for c in 'ICM': policy.bundle['selected']['gates'][c]['threshold_scaled'] = 0.
    elif arm == 'ICM_RANDOM_RATE_CONTROLLED':
        random_policy = load('release_random_policy', EXP/'shared_sl_ablations_b5000_v2/policy_v2.py')
        policy = random_policy.RateControlledRandom(config['random_targets'], random_policy.policy_seed(task['instance'], task['seed']))
    engine_arm = SHARED if arm in ('ICM_SHARED_ZERO_THRESHOLD', 'ICM_RANDOM_RATE_CONTROLLED') else 'BASE' if arm == STANDARD else arm
    def factory(*args, **kwargs):
        return p.BudgetController(*args, settings=settings, arm=engine_arm, learned=policy, **kwargs)
    output.mkdir(parents=True)
    entry = copy.deepcopy(packet['instance'])
    entry['workbook'] = str(folder/packet['workbook'])
    original, counts = {}, None
    if task['dataset'] == 'network':
        entry['input_folder'] = str(folder/'optimization_inputs')
        original, counts = network_hooks(p, entry, config['network']['network_profile'])
    standard_stats = {}
    if arm == STANDARD:
        kernel = load('release_standard_kernel', EXP/'standard_nsga2_alpha08_v1/kernel.py')
        original.update({k: getattr(base, k) for k in ('run_nsga2', 'dominates')})
        base.run_nsga2 = kernel.make_solver(base, config['standard_protocol'], standard_stats)
        base.dominates = kernel.dominates
        norm = read(EXP/'formal_icm_s0_v1/assets/reward_normalization.json')
    else:
        original['clear_inherited_evaluation_cache'] = base.clear_inherited_evaluation_cache
        base.clear_inherited_evaluation_cache = lambda *args: None
        norm = config['normalization']
    # Keep the signed instance byte-level meaning; local paths are hook arguments only.
    write(output/'instance.json', packet['instance'])
    started = time.monotonic()
    try:
        result = p.run_episode(folder/packet['workbook'], output/'instance.json', output, None,
            p.legacy_learning.normalizer(norm), algorithm_seed=task['seed'], evaluation_budget=5000,
            pop_size=250, generations=1000000, evaluation_mode='ccp', component='BASE',
            scenario_count=100, ccp_confidence=.8, uncertainty_profile='transport_border_saa_v1',
            inference_controller_factories={'BASE': factory}, method_override=arm if arm == STANDARD else engine_arm)
    finally:
        for k, v in original.items(): setattr(base, k, v)
    cfg = read(output/'configuration.json')
    require(cfg['scenario_digest'] == packet['source_config']['scenario_digest'], 'Optimization draws failed exact reproduction')
    require(result['real_objective_evaluation_count'] in (4999, 5000) and result['hidden_candidate_objective_evaluations'] == 0, 'Budget mismatch')
    require(counts is None or counts == dict(paths=1, scenarios=1, options=1), 'Network inputs unused')
    front = read(output/'final_feasible_nondominated.json')
    result.update(alpha=.8, method=arm, seed=task['seed'], instance=task['instance'], final_solutions=len(front),
                  release_commit=config['release_commit'], wall_seconds=time.monotonic()-started,
                  standard_kernel=standard_stats, reporting='Final feasible nondominated decisions only')
    # Remove diagnostic search-checkpoint HV fields from the public run record.
    for field in ('milestone_hv', 'budget_fronts', 'final_hypervolume'):
        result.pop(field, None)
    write(output/'RUN_COMPLETE.json', result)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); run(a.task, a.out)
