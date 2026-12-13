from rank_math import require, mean, signed_rank, holm

SHARED = "ICM_SHARED_SUPERVISED"

INDEPENDENT = "ICM_INDEPENDENT"

METHODS = [
    "BASE", "I_RULE", "I_LEARN", "C_RULE", "C_LEARN", "M_RULE", "M_LEARN",
    "ICM_HEURISTIC", SHARED, INDEPENDENT,
    "ICM_TERMINAL_PPO", "ICM_RANDOM_RATE_CONTROLLED",
]

CONFIGS = [f"S{i}" for i in range(9)]

GROUPS = {"Small": ["S1", "S2", "S3"],
          "Medium": ["S4", "S0", "S5"], "Large": ["S6", "S7", "S8"]}

SEEDS = ["993001", "993002", "993003"]

def analyse(group, data, original_rows):
    results, paired, method_means = [], [], []
    scopes = [("A", c, [c], False) for c in CONFIGS]
    scopes += [("B", g, cfgs, True) for g, cfgs in GROUPS.items()]
    scopes += [("C", "Overall", CONFIGS, True)]
    for table, scope, cfgs, aggregate in scopes:
        keys = [(c, f"joint-confirm-{c}-{i:03d}") for c in cfgs for i in (1, 2)]
        labels = keys if aggregate else [k + (s,) for k in keys for s in SEEDS]
        samples = {}
        for method in METHODS:
            if aggregate:
                samples[method] = [mean([data[method, c, inst, s] for s in SEEDS])
                                   for c, inst in keys]
            else:
                samples[method] = [data[(method,) + key] for key in labels]
        if table == "B":
            for method in METHODS:
                method_means.append(dict(row_type="group_method_mean",
                    evaluation_group=group, table="B", scope=scope,
                    method=method, n=6, mean_hv=float(mean(samples[method]))))
        family = []
        for method in METHODS:
            if method == SHARED:
                continue
            x, y = samples[SHARED], samples[method]
            d = [a-b for a, b in zip(x, y)]
            record = dict(row_type="comparison", evaluation_group=group,
                table=table, scope=scope,
                unit="instance_seed_mean" if aggregate else "instance_seed_run",
                shared_method=SHARED, other_method=method,
                primary=method == INDEPENDENT, n=len(d),
                mean_shared=float(mean(x)), mean_other=float(mean(y)),
                mean_difference=float(mean(d)),
                wins=sum(v > 0 for v in d), ties=sum(v == 0 for v in d),
                losses=sum(v < 0 for v in d), p_holm="", holm_family_size=0,
                **signed_rank(d))
            family.append(record)
            for label, a, b in zip(labels, x, y):
                paired.append(dict(evaluation_group=group, table=table, scope=scope,
                    other_method=method, configuration=label[0], instance=label[1],
                    seed="mean_of_993001_993002_993003" if aggregate else label[2],
                    shared_hv=float(a), other_hv=float(b), difference=float(a-b),
                    shared_exact=str(a), other_exact=str(b), difference_exact=str(a-b)))
        holm(family)
        results.extend(family)
    require(len(results) == 143 and len(method_means) == 36, "Unexpected result counts")
    return results, method_means

