#!/usr/bin/env python3
"""Published entry: P80 final sets, independent scenarios, common HV boundaries."""
import argparse
import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
from release_common import *

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def check(which):
    if which == 'search':
        from runtime import search_runtime
        p = search_runtime()
        config = read(HERE/'REPRODUCE.json')
        for name, cls in (('shared', p.SharedPolicy), ('independent', p.IndependentPolicy), ('ppo', p.PilotPolicy)):
            folder = HERE/config['models'][name]
            bundle = read(folder/'BUNDLE.json')
            if all((folder/f).is_file() for f in bundle['checkpoints']):
                policy = cls(folder)
                require(policy.bundle['settings']['confidence'] == .8, 'Not a P80 model')
                print('PASS frozen model load:', name)
            else:
                print('OMITTED large model files:', name, '(restore as documented before search)')
        require((p.base.CROSSOVER_RATE, p.base.MUTATION_RATE) == (.9, .15), 'Search probabilities differ')
    else:
        from runtime import evaluator_runtime
        import evaluation_adapter
        import validation_adapter
        from reporting import exact_hv_function
        ev = evaluator_runtime()
        require(callable(ev.Evaluator.evaluate), 'Evaluator import failed')
        require(abs(exact_hv_function(HERE/'expanda')([[0., 0., 0.]], [1.1]*3)/1.331-1.) < 1e-12, 'Exact HV check failed')
    # Modules must come from the extracted release, never the original checkout.
    for module in list(sys.modules.values()):
        file = getattr(module, '__file__', None)
        if file and ('/expanda/' in str(file)):
            require(HERE in Path(file).resolve().parents, 'Runtime leaked to source checkout: '+str(file))
    print('PASS portable', which, 'imports; no search/evaluation/training')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=('main_alpha08', 'network'))
    ap.add_argument('--mode', choices=('report', 'search', 'reevaluate'), default='report')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--search-results', type=Path)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--check-part', choices=('search', 'evaluation'), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.check_part:
        check(a.check_part); return
    if a.check:
        for path in HERE.rglob('*.py'):
            ast.parse(path.read_text(), filename=str(path))
        for part in ('search', 'evaluation'):
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--check-part', part], check=True)
        print('PASS all packaged Python syntax'); return
    require(a.dataset and a.out, '--dataset and --out required')
    out = a.out.resolve()
    require(not out.exists(), 'Output already exists; nothing overwritten')
    dataset = HERE/'inputs'/a.dataset
    if a.mode == 'report':
        from reporting import report, exact_hv_function
        report(dataset, out, exact_hv_function(HERE/'expanda'))
    elif a.mode == 'search':
        out.mkdir(parents=True)
        tasks = read(dataset/'SEARCH_TASKS.json')
        for i, task in enumerate(tasks):
            tp = out/'tasks'/f'{i:04d}.json'; write(tp, task)
            dest = out/task['instance']/(task['method']+'_'+str(task['seed']))
            print('[SEARCH]', i, '/', len(tasks), task, flush=True)
            subprocess.run([sys.executable, '-B', str(HERE/'search.py'), '--task', str(tp), '--out', str(dest)], check=True)
        write(out/'COMPLETE.json', dict(completed=True, searches=len(tasks), alpha=.8))
    else:
        out.mkdir(parents=True)
        manifest = copy.deepcopy(read(dataset/'DATASET.json'))
        for i, g in enumerate(manifest['groups']):
            dest = out/'inputs'/g['folder']
            cmd = [sys.executable, '-B', str(HERE/'reevaluate.py'), '--dataset', str(dataset),
                   '--instance', g['instance'], '--out', str(dest)]
            if a.search_results: cmd += ['--search-results', str(a.search_results.resolve())]
            subprocess.run(cmd, check=True)
            g['inputs_sha256'] = digest(dest/'INPUTS.json'); g['p80_sha256'] = digest(dest/'P80.npz')
        write(out/'inputs/DATASET.json', manifest)
        from reporting import report, exact_hv_function
        report(out/'inputs', out/'results', exact_hv_function(HERE/'expanda'))
    print('COMPLETE:', out)


if __name__ == '__main__':
    main()
