import ast
import copy
import csv
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

D = Path(__file__).resolve().parent
E = Path('/home/lunet/cokt2/uncertainty-learning-components/expanda')
S = E / 'results/s10_confidence_ev_20261208T134640Z_15729'
T = S / 'code/expanda/s10_frozen_extension_v1'
P = E.parents[1] / 'freight_repair_f3b86f65/stage/freight_reproduction'
A = P / 'data/s10'
BOUNDS = A / 'HV_BOUNDS.json'
OOS = A / 'OOS_PER_RUN_HV.csv'
RUNS = A / 'RUNS_LONG.csv'
ARMS = ('Enhanced_EV', 'Enhanced_CCP', 'Shared_C_off')
NAMES = ('joint-confirm-S10-001', 'joint-confirm-S10-002')
SEEDS = (993001, 993002, 993003)


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def put(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def table(path, records):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def original(name, seed, tag):
    r, = [x for x in rows(RUNS)
          if x['instance'] == name and int(x['seed']) == seed
          and x['combination'] == tag]
    path = Path(r['front_path'])
    for candidate in (path, S / path, E / path):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f'{RUNS}: {name}, {seed}, {tag}: {path}')


def reference(name, seed, tag):
    r, = [x for x in rows(OOS)
          if x['instance'] == name and int(x['seed']) == seed
          and x['combination'] == tag and x['realisations'] == '1000'
          and x['statistic'].upper() == 'P80']
    return r


def pair_dir(name, seed):
    return D / f'{name}_{seed}'


def score(name, seed, arm):
    import numpy as np
    sys.path.insert(0, str(P / 'code'))
    import frozen_evaluation as fe
    import confidence as c

    job = pair_dir(name, seed) / arm
    if arm == 'archive':
        fronts = {k: original(name, seed, k) for k in ('EV', 'a80_80_80')}
    else:
        fronts = {arm: Path(read(job / 'search.json')['front'])}

    ev = fe.evaluator_runtime()
    data = P / 'data/evaluation'
    entry = read(data / 'PANELS.json')[name]
    folder = data / 'instances' / name
    book = P / entry['workbook']
    engine = fe.evaluator(ev, folder / 'instance.json',
                          read(folder / 'config.json'), book, .8)
    rule = read(BOUNDS)['instances'][name]
    out = {}
    panels = [(100, S / 'inputs' / name / 'optimization_100'),
              (1000, data / 'scenarios' / f'{name}_1000')]

    if arm == 'Enhanced_EV':
        expected_inputs = Path(read(S / 'PLAN.json')['scenarios'][name]['expected_inputs'])
        panels.insert(0, (1, expected_inputs))
    for n, stem in panels:
        meta = read(stem.with_suffix('.json'))
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as f:
            travel, border = f['travel'], f['border']
        sc = ev.base.ScenarioSet(
            size=meta['size'], seed=meta['seed'], stochastic=meta['stochastic'],
            travel_multiplier={tuple(k): travel[i] for i, k in enumerate(meta['travel_keys'])},
            border_delay_h={tuple(k): border[i] for i, k in enumerate(meta['border_keys'])},
            arc_border_event={tuple(k): tuple(v) for k, v in meta['arc_border_event']},
            border_event_mean_h={tuple(k): v for k, v in meta['border_event_mean_h']})
        digest = ev.scenario_digest(sc)
        ccp_cfg = original(name, seed, 'a80_80_80').parent / 'configuration.json'
        expected = read(ccp_cfg)['scenario_digest'] if n == 100 else entry['panels']['1000']
        if n == 1:
            expected = read(original(name, seed, 'EV').parent / 'configuration.json')['scenario_digest']
        check(sc.size == n and (n == 1 or sc.stochastic) and digest == expected,
              (stem, digest, expected))

        ev.base.ACTIVE_SCENARIO_SET = sc
        ev.base._PATH_SCENARIO_CACHE = {}
        cache = {}
        for tag, front in fronts.items():
            records = []
            for pos, plan in enumerate(read(front)):
                key = fe.exact_id(plan)
                if key not in cache:
                    values = np.asarray(engine.evaluate(plan)[0], dtype=float)
                    check(values.shape == (3, n) and np.isfinite(values).all(), (front, key))
                    rank = (4 * n + 4) // 5 - 1
                    cache[key] = np.partition(values, rank, axis=1)[:, rank]
                q = cache[key]
                if (n == 1 and tag == 'Enhanced_EV') or (
                        n == 100 and tag in ('a80_80_80', 'Enhanced_CCP', 'Shared_C_off')):
                    obj = plan['optimisation_objectives']
                    np.testing.assert_allclose(
                        q, [obj[k] for k in ('cost', 'emission', 'makespan')],
                        rtol=1e-10, atol=1e-8,
                        err_msg=f'{front}, front row {pos}')
                records.append(dict(row=pos, decision=key, cost=q[0],
                                    emissions=q[1], makespan=q[2]))

            check(records, f'Empty front: {front}')
            pts = job / f'{tag}_P80_{n}.csv'
            value = float(c.hv([[r[k] for k in ('cost', 'emissions', 'makespan')]
                                for r in records], rule))
            item = dict(hv=value, points=str(pts), front=str(front), bounds=str(BOUNDS),
                        bounds_key=name, scenario_json=str(stem.with_suffix('.json')),
                        samples=str(stem.with_suffix('.npz')), digest=digest,
                        instance=str(folder / 'instance.json'), config=str(folder / 'config.json'),
                        workbook=str(book), evaluation_code=str(Path(fe.__file__).resolve()),
                        hv_code=str(Path(c.__file__).resolve()))
            if n == 1000 and arm == 'archive':
                r = reference(name, seed, tag)
                check(abs(float(r['hv']) - value) < 1e-9 and
                      read(r['source'])['scenario_digest'] == digest,
                      (front, 'Table 15 mismatch', value, r['hv']))
                item.update(table15_hv=float(r['hv']), table15_csv=str(OOS),
                            table15_source=r['source'])
            table(pts, records)
            out.setdefault(tag, {})[str(n)] = item
    put(job / 'score.json', out)


def search(name, seed, arm):
    sys.path.insert(0, str(T))
    import worker

    job = pair_dir(name, seed) / arm
    tag = 'EV' if arm == 'Enhanced_EV' else 'a80_80_80'
    task, = [t for t in read(S / 'TASKS.json')['tasks']
             if t['tag'] == tag and t['entry']['instance_id'] == name
             and int(t['seed']) == seed]
    archive_cfg = original(name, seed, tag).parent / 'configuration.json'
    old = read(archive_cfg)

    # Reuse the archived search setup, including its formulation-specific
    # scenario hooks. Intercept only the call that constructs/runs the episode.
    tree = ast.parse(textwrap.dedent(inspect.getsource(worker.search)))
    site, = [v for v in ast.walk(tree) if isinstance(v, ast.Call)
             and isinstance(v.func, ast.Attribute) and v.func.attr == 'run_episode']
    site.args.insert(0, site.func.value)
    site.func = ast.Name(id='diagnostic_episode', ctx=ast.Load())

    class Finished(Exception):
        pass

    def episode(p, *args, **kw):
        fn = p.run_episode
        call = inspect.signature(fn).bind(*args, **kw)
        a = call.arguments
        check(int(a['evaluation_budget']) == 5000 and int(a['algorithm_seed']) == seed,
              ('budget or seed', a.keys()))
        dest = Path(a['out']).resolve()
        check(dest.is_relative_to(job), ('unexpected episode output', dest))
        check(a['component'] == 'BASE' and 'BASE' in a['inference_controller_factories'],
              ('unexpected controller factory', arm))

        cls = p.BudgetController
        prior = cls.__init__
        holders = []
        audit = {}

        def init(self, *args, **kwargs):
            check('learned' in kwargs and kwargs.get('arm') == 'ICM_SHARED_SUPERVISED',
                  ('unexpected archived controller', kwargs.get('arm'), list(kwargs)))
            if arm == 'Shared_C_off':
                bundle = kwargs['learned'].bundle
                gates = bundle['selected']['gates']
                before = copy.deepcopy(gates)
                gates['C']['disabled'] = True
                intended = copy.deepcopy(before)
                intended['C']['disabled'] = True
                check(gates == intended, 'Unexpected gate change')
                audit.update(before=before, after=copy.deepcopy(gates),
                             weights=bundle.get('checkpoint_sha256', {}))
            else:
                kwargs.update(arm='BASE', learned=None)
            prior(self, *args, **kwargs)
            holders.append(self)
            controls = [bool(getattr(self, k)) for k in
                        ('controls_initialization', 'controls_crossover', 'controls_mutation')]
            expected = [True] * 3 if arm == 'Shared_C_off' else [False] * 3
            check(controls == expected, ('component controls', controls, expected))

        if arm != 'Shared_C_off':
            a['method_override'] = 'BASE'
        cls.__init__ = init
        try:
            start = time.monotonic()
            r = fn(*call.args, **call.kwargs)
            elapsed = time.monotonic() - start
        finally:
            cls.__init__ = prior

        ctl, = holders
        sel = ctl.selection
        count = int(r['real_objective_evaluation_count'])
        check(count in (4999, 5000) and r['hidden_candidate_objective_evaluations'] == 0,
              ('evaluation budget', count))
        if arm == 'Shared_C_off':
            check(sel['C']['calls'] > 0 and sel['C']['switches'] == 0, sel)
        else:
            check(all(sel[k]['calls'] == 0 for k in 'ICM'), sel)
        front = dest / 'final_feasible_nondominated.json'
        cfg = dest / 'configuration.json'
        new = read(cfg)
        if arm == 'Enhanced_EV':
            check(old['alpha'] is None or old['alpha'] == new['alpha'],
                  ('archived EV alpha', old['alpha'], new['alpha']))
            check(int(new['training_size']) == 1, ('EV training size', new['training_size']))
        else:
            check(new['alpha'] == old['alpha'] == 0.8,
                  ('CCP alpha', new['alpha'], old['alpha']))
        for k in ('scenario_digest', 'training_size', 'seeds'):
            check(new[k] == old[k], (k, new[k], old[k]))
        check(bool(read(front)), front)
        put(job / 'search.json', dict(
            instance=name, seed=seed, arm=arm, task=task, plan=str(S / 'PLAN.json'),
            tasks=str(S / 'TASKS.json'), original_config=str(archive_cfg),
            worker=inspect.getsourcefile(worker.search), controller=inspect.getsourcefile(cls),
            episode=inspect.getsourcefile(fn), front=str(front), configuration=str(cfg),
            budget=5000, evaluations=count, selection=sel, gates=audit,
            optimisation_seconds=float(r['optimisation_seconds']), episode_wall_seconds=elapsed))
        raise Finished()

    scope = dict(worker.search.__globals__, diagnostic_episode=episode)
    exec(compile(ast.fix_missing_locations(tree), str(T / 'worker.py'), 'exec'), scope)
    dest = job / 'attempt'
    dest.mkdir()
    try:
        scope['search'](S, task, dest)
    except Finished:
        return
    raise RuntimeError('Archived search did not call the diagnostic episode')


def driver():
    def run(phase, name, seed, arm):
        job = pair_dir(name, seed) / arm
        job.mkdir(parents=True, exist_ok=True)
        log = job / (phase + '.log')
        print(phase, name, seed, arm, log, flush=True)
        with log.open('x') as f:
            proc = subprocess.run([sys.executable, '-Bu', __file__, phase, name, str(seed), arm],
                                  stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(str(log) + '\n' + '\n'.join(log.read_text().splitlines()[-18:]))

    pairs = [(n, s) for n in NAMES for s in SEEDS]
    for n, s in pairs:
        if not (pair_dir(n, s) / 'archive/score.json').is_file():
            run('score', n, s, 'archive')
    print('PASS: archived EV and CCP calibrated for all six pairs', flush=True)

    results = []
    for n, s in pairs:
        base = pair_dir(n, s)
        baseline = read(base / 'archive/score.json')['EV']
        for arm in ARMS:
            if not (base / arm / 'search.json').is_file():
                run('search', n, s, arm)
            else:
                print('REUSED completed search', n, s, arm, flush=True)
            run('score', n, s, arm)
            job = base / arm
            sc = read(job / 'score.json')[arm]
            stats = read(job / 'search.json')
            row = dict(instance=n, seed=s, arm=arm, budget=5000,
                       evaluations=stats['evaluations'])
            for size in ('1000', '100'):
                val = sc[size]['hv']
                ref = baseline[size]['table15_hv'] if size == '1000' else baseline[size]['hv']
                check(ref > 0, 'Zero archived EV HV')
                row['HV_' + size] = val
                row['Table15_EV_' + size] = ref
                row['vs_Table15_EV_pct_' + size] = 100 * (val / ref - 1)
                delta = ''
                if arm == 'Enhanced_CCP':
                    x = read(base / 'Enhanced_EV/score.json')['Enhanced_EV'][size]['hv']
                    check(x > 0, 'Zero Enhanced EV HV')
                    delta = 100 * (val / x - 1)
                row['Enhanced_CCP_vs_Enhanced_EV_pct_' + size] = delta
            cnt = stats['selection']['C']
            row.update(
                C_switches=cnt['switches'] if arm == 'Shared_C_off' else '',
                C_calls=cnt['calls'] if arm == 'Shared_C_off' else '',
                C_replacement_pct=100 * cnt['switches'] / cnt['calls'] if arm == 'Shared_C_off' else '',
                search_seconds=stats['optimisation_seconds'],
                episode_wall_seconds=stats['episode_wall_seconds'],
                search_source=str(job / 'search.json'), HV_source=str(job / 'score.json'),
                baseline_source=str(base / 'archive/score.json'),
                Enhanced_EV_source=str(base / 'Enhanced_EV/score.json') if arm == 'Enhanced_CCP' else '')
            put(job / 'result.json', row)
            results.append(row)
            print('DONE', n, s, arm, 'HV1000', row['HV_1000'], 'HV100', row['HV_100'],
                  'vs Table15 EV (%)', row['vs_Table15_EV_pct_1000'], flush=True)
    table(D / 'PER_RUN.csv', results)
    print('COMPLETE', len(results), D / 'PER_RUN.csv', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        driver()
    else:
        phase, name, seed, arm = sys.argv[1:]
        {'score': score, 'search': search}[phase](name, int(seed), arm)
