"""Portable final-front P80 reporting; no search, sampling or model loading."""
from collections import defaultdict
from statistics import mean, stdev
import importlib.util
import sys
import numpy as np
from release_common import *


def exact_hv_function(exp):
    path = exp/'formal_icm_s0_v1/src/support/transformer_ppo/archive.py'
    spec = importlib.util.spec_from_file_location('release_exact_archive', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.exact_hv_3d


def equal_mean(rows, field):
    if not rows or any(r[field] is None for r in rows):
        return None
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row['configuration']][row['pair_instance']].append(row[field])
    return mean(mean(mean(values) for values in instances.values()) for instances in groups.values())


def bootstrap(rows, field, seed):
    if any(r[field] is None for r in rows):
        return [None, None]
    rng = np.random.default_rng(seed)
    configurations = sorted({r['configuration'] for r in rows})
    estimates = np.zeros(50000)
    for cfg in configurations:
        part = [r for r in rows if r['configuration'] == cfg]
        instances = sorted({r['pair_instance'] for r in part})
        values = np.asarray([[r[field] for r in sorted(part, key=lambda x: x['seed'])
                              if r['pair_instance'] == i] for i in instances])
        require(values.ndim == 2 and values.shape[1] == 3, 'Bootstrap needs paired three-seed panel')
        n, k = values.shape
        ii = rng.integers(0, n, (50000, n))
        ss = rng.integers(0, k, (50000, n, k))
        estimates += values[ii[:, :, None], ss].mean(axis=(1, 2))/len(configurations)
    return np.quantile(estimates, [.025, .975]).tolist()


def hv(points, bounds, function):
    if len(points) == 0:
        return 0.
    lo, hi = np.asarray(bounds['minimum']), np.asarray(bounds['maximum'])
    z = (points-lo)/np.where(hi > lo, hi-lo, 1.)
    require(np.isfinite(z).all() and (z >= -1e-10).all() and (z <= 1+1e-10).all(),
            'Common bounds do not cover every final solution')
    value = float(function(z.tolist(), [1.1]*3)/1.331)
    require(0 <= value <= 1+1e-10, 'Invalid HV')
    return value


def report(dataset, out, function):
    """Dataset contains exact final decisions and source P80s; no checkpoints."""
    dataset, out = Path(dataset), Path(out)
    require(not out.exists(), 'Output exists; choose a new directory: '+str(out))
    manifest = read(dataset/'DATASET.json')
    require(manifest['alpha'] == .8 and manifest['sizes'] == list(SIZES), 'Wrong evaluation protocol')
    groups, arrays, bounds = [], {}, {}
    for item in manifest['groups']:
        folder = dataset/item['folder']
        require(digest(folder/'INPUTS.json') == item['inputs_sha256'] and
                digest(folder/'P80.npz') == item['p80_sha256'], 'Portable inputs changed')
        packet = read(folder/'INPUTS.json')
        with np.load(folder/'P80.npz', allow_pickle=False) as a:
            arrays[item['instance']] = {tag: a[tag].copy() for tag in TAGS}
        for values in arrays[item['instance']].values():
            require(values.shape == (len(packet['decisions']), 3) and np.isfinite(values).all(), 'P80 dimensions')
        groups.append((item, packet))
    for unit in sorted({g['bounds_unit'] for g, p in groups}):
        selected = [arrays[g['instance']][tag] for g, p in groups if g['bounds_unit'] == unit for tag in TAGS]
        vectors = np.concatenate(selected, axis=0)
        require(len(vectors) > 0, 'No objective values for '+unit)
        bounds[unit] = dict(minimum=vectors.min(0).tolist(), maximum=vectors.max(0).tolist(),
                            reference=[1.1]*3, divisor=1.331, scope=manifest['bounds_scope'])
    runs, counts = [], []
    for group, packet in groups:
        ids = {d['exact_decision_id']: i for i, d in enumerate(packet['decisions'])}
        for run in packet['runs']:
            selected = [ids[m['exact_decision_id']] for m in packet['memberships']
                        if (m['method'], m['seed']) == (run['method'], run['seed'])]
            require(len(selected) == run['final_solutions'], 'Final membership mismatch')
            common = {k: run[k] for k in ('table', 'configuration', 'network', 'instance',
                                         'pair_instance', 'method', 'seed', 'search_seconds',
                                         'actual_search_evaluations', 'final_solutions')}
            counts.append(common)
            for n, tag in zip(SIZES, TAGS):
                runs.append(dict(**common, method_label=LABELS.get(run['method'], run['method']),
                    evaluation_scenarios=n, scenario_group=tag, alpha=.8,
                    bounds_unit=group['bounds_unit'], hv=hv(arrays[group['instance']][tag][selected],
                                                           bounds[group['bounds_unit']], function)))
    require(len(counts) == manifest['expected_searches'] and len(runs) == 3*len(counts), 'Incomplete release panel')
    index = {(r['instance'], r['method'], r['seed'], r['evaluation_scenarios']): r for r in runs}
    require(len(index) == len(runs), 'Duplicate run')
    pairs = []
    for r in runs:
        for reference in ('BASE', manifest['standard_method']):
            b = index[r['instance'], reference, r['seed'], r['evaluation_scenarios']]
            pairs.append(dict(**r, reference_method=reference, reference_network=r['network'],
                reference_hv=b['hv'], reference_search_seconds=b['search_seconds'],
                comparison='within_network', relative_percent=relative(r['hv'], b['hv']),
                hv_difference=r['hv']-b['hv'], wtl=wtl(r['hv'], b['hv'])))
        if manifest['kind'] == 'network' and r['method'] == SHARED and r['network'] == 'large':
            matches = [b for b in runs if b['pair_instance'] == r['pair_instance'] and b['seed'] == r['seed']
                       and b['method'] == SHARED and b['network'] == 'small'
                       and b['evaluation_scenarios'] == r['evaluation_scenarios']]
            require(len(matches) == 1, 'Missing cross-network pair')
            b = matches[0]
            pairs.append(dict(**r, reference_method=SHARED, reference_network='small', reference_hv=b['hv'],
                reference_search_seconds=b['search_seconds'], comparison='large_vs_small',
                relative_percent=relative(r['hv'], b['hv']), hv_difference=r['hv']-b['hv'], wtl=wtl(r['hv'], b['hv'])))
    keys = ('table', 'network', 'method', 'reference_method', 'reference_network', 'evaluation_scenarios', 'comparison')
    groups_by_key = defaultdict(list)
    for r in pairs:
        groups_by_key[tuple(r[k] for k in keys)].append(r)
    summaries = []
    for key, records in sorted(groups_by_key.items()):
        configs = sorted({r['configuration'] for r in records})
        for cfg in (['ALL']+configs if manifest['kind'] == 'main' else configs):
            part = records if cfg == 'ALL' else [r for r in records if r['configuration'] == cfg]
            identity = dict(zip(keys, key)); identity['configuration'] = cfg
            seed = int(canonical(identity)[:8], 16)
            self_comparison = identity['method'] == identity['reference_method'] and identity['comparison'] == 'within_network'
            interval = [None, None] if self_comparison else bootstrap(part, 'relative_percent', seed)
            times, refs = [r['search_seconds'] for r in part], [r['reference_search_seconds'] for r in part]
            summaries.append(dict(**identity, method_label=LABELS.get(identity['method'], identity['method']),
                runs=len(part), mean_hv=equal_mean(part, 'hv'), reference_mean_hv=equal_mean(part, 'reference_hv'),
                mean_relative_percent=equal_mean(part, 'relative_percent'), ci95_low=interval[0], ci95_high=interval[1],
                W=None if self_comparison else sum(r['wtl'] == 'W' for r in part),
                T=None if self_comparison else sum(r['wtl'] == 'T' for r in part),
                L=None if self_comparison else sum(r['wtl'] == 'L' for r in part),
                runtime_mean_s=mean(times), runtime_sd_s=stdev(times),
                reference_runtime_mean_s=mean(refs), reference_runtime_sd_s=stdev(refs),
                runtime_ratio=mean(times)/mean(refs), undefined_relative_pairs=sum(r['relative_percent'] is None for r in part),
                wtl_absolute_tolerance=.01, bootstrap_seed=seed, bootstrap_replicates=50000))
    out.mkdir(parents=True)
    write(out/'BOUNDS.json', bounds)
    csv_write(out/'PER_RUN_HV.csv', runs)
    csv_write(out/'FINAL_FRONT_COUNTS_AND_TIME.csv', counts)
    csv_write(out/'PER_PAIR_HV.csv', pairs)
    csv_write(out/'SUMMARY.csv', summaries)
    for n in SIZES:
        csv_write(out/f'RESULTS_{n}.csv', [r for r in summaries if r['evaluation_scenarios'] == n])
    for ref, name in (('BASE', 'VERSUS_ADAPTED.csv'), (manifest['standard_method'], 'VERSUS_STANDARD.csv')):
        csv_write(out/name, [r for r in summaries if r['reference_method'] == ref])
    if manifest['kind'] == 'network':
        csv_write(out/'EXPANSION.csv', [r for r in summaries if r['comparison'] == 'large_vs_small'])
        csv_write(out/'TRANSFER.csv', [r for r in summaries if r['network'] == 'small' and r['method'] == SHARED
                                      and r['reference_method'] == 'BASE'])
    else:
        for table in ('Table5', 'Table6'):
            csv_write(out/(table+'.csv'), [r for r in summaries if r['table'] == table])
    differences = []
    for r in runs:
        if r['evaluation_scenarios'] != 100:
            continue
        for a, b in ((100, 1000), (100, 5000), (1000, 5000)):
            x, y = [index[r['instance'], r['method'], r['seed'], n]['hv'] for n in (a, b)]
            differences.append(dict(instance=r['instance'], configuration=r['configuration'], network=r['network'],
                method=r['method'], seed=r['seed'], comparison=f'{a}_vs_{b}', hv_a=x, hv_b=y,
                relative_percent=relative(x, y)))
    csv_write(out/'SCENARIO_DIFFERENCES.csv', differences)
    write(out/'REPORT.json', dict(completed=True, alpha=.8, sizes=list(SIZES),
        quantile_ranks=[80, 800, 4000], searches=len(counts), hv_records=len(runs),
        bounds_scope=manifest['bounds_scope'], new_searches=0, new_objective_evaluations=0,
        training_updates=0, wtl_absolute_tolerance=.01,
        bootstrap='50000; configurations fixed, instances then paired seeds resampled',
        aggregation='paired percentages -> seed mean -> instance mean -> equal configuration mean'))
    return runs
