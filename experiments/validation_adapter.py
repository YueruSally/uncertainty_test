import math, hashlib, json
from release_common import *
OBJECTIVES=("cost","emission","makespan")

def vector(row):
    return [float(row['optimisation_objectives'][o]) for o in OBJECTIVES]


def exact_id(row):
    blocks = []
    for block in row['decision']:
        allocations = [dict(nodes=a['nodes'], modes=a['modes'], share=a['share'])
                       for a in block['allocations']]
        blocks.append(dict(origin=block['origin'], destination=block['destination'],
                           batch_id=block['batch_id'], allocations=sorted(allocations, key=canonical)))
    return canonical(sorted(blocks, key=canonical))


def saved_fingerprint(row):
    """Same canonical representation as frozen decision_signature, without loading a solver."""
    blocks = []
    for block in row['decision']:
        key = (block['origin'], block['destination'], int(block['batch_id']))
        allocations = []
        for a in block['allocations']:
            share = round(float(a['share']), 12)
            if share == 0:
                share = 0.0
            allocations.append((tuple(a['nodes']), tuple(a['modes']), f'{share:.12f}'))
        blocks.append((key, tuple(sorted(allocations))))
    data = json.dumps(sorted(blocks), ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def validate_decision(row, entry):
    expected = {(b['origin'], b['destination'], int(b['batch_id'])) for b in entry['batches']}
    found = [(b['origin'], b['destination'], int(b['batch_id'])) for b in row['decision']]
    require(len(found) == len(expected) and set(found) == expected, '决策中批次缺失、重复或不符')
    require(row['training_feasible'] is True and all(math.isfinite(x) for x in vector(row)),
            '原最终解不是有限目标的可行解')
    require(saved_fingerprint(row) == row['decision_fingerprint'], '保存的决策与指纹不符')
    for block in row['decision']:
        alloc = block['allocations']
        require(bool(alloc), '批次没有路径分配')
        shares = [float(a['share']) for a in alloc]
        require(all(math.isfinite(s) and s >= 0 for s in shares)
                and abs(sum(shares) - 1) <= 1e-8, '路径份额不合法')
        for a in alloc:
            require(len(a['nodes']) >= 2 and len(a['modes']) == len(a['nodes']) - 1
                    and a['nodes'][0] == block['origin'] and a['nodes'][-1] == block['destination'],
                    '路径节点、运输方式或起讫点不完整')

