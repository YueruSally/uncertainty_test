from release_common import require


def evaluator(ev, entry_path, config, workbook, alpha):
    """Same frozen restore/evaluate methods, with an explicit workbook for Table 7."""
    class WorkbookEvaluator(ev.Evaluator):
        def __init__(self):
            base = ev.base
            self.entry, self.batches = ev.read_instance(entry_path)
            self.uncertainty = config['uncertainty']
            base.BORDER_EVENT_DEFINITIONS = base.load_border_event_definitions(base.DEFAULT_BORDER_EVENT_DATA_FILE)
            (_, _, self.hold, self.proc, self.trans_cost, self.arcs, timetables, _,
             self.wait_cost, self.wait_emission, self.carbon, _, _, self.trans_map,
             border, self.theta, _) = base.load_network_from_extended(str(workbook))
            self.border = (base.load_border_delay_map_from_workbook(workbook,
                include_customs=self.uncertainty['border_include_customs'])
                if self.uncertainty['border_mean_source'] == 'node_border' else border)
            self.tt = base.build_timetable_dict(timetables)
            self.arcs_lookup, self.paths = base.build_arc_lookup(self.arcs), {}
            for batch in self.batches:
                batch.penalty_per_teu_h = base.DEFAULT_LATE_PENALTY_USD_PER_TEU_H
            base.ACTIVE_MUTATION_LOGGER = None
            base.RISK_METRIC = 'ccp'
            base.CONFIDENCE_COST = base.CONFIDENCE_EMISSION = base.CONFIDENCE_TIME = alpha
    return WorkbookEvaluator()


def project_scenarios(np, ev, evaluator, master):
    """Project large-network draws onto small network, exactly as original Table 7."""
    u = evaluator.uncertainty
    expected = ev.base.build_scenario_set(evaluator.arcs, evaluator.border, 1, master.seed,
        stochastic=False, border_event_definitions=ev.base.BORDER_EVENT_DEFINITIONS,
        **{k: u[k] for k in ('mode_time_cv', 'mode_time_max_factor', 'border_delay_cv',
                            'border_delay_max_factor', 'border_mean_source')})
    keys = sorted({(a.from_node, a.to_node, a.mode) for a in evaluator.arcs})
    require(all(master.arc_border_event.get(k) == expected.arc_border_event.get(k) for k in keys),
            '共有弧的口岸事件映射不同')
    require(all(master.border_event_mean_h.get(k) == v for k, v in expected.border_event_mean_h.items()),
            '共有口岸均值不同')
    scenario = ev.base.ScenarioSet(size=master.size, seed=master.seed, stochastic=True,
        travel_multiplier={k: master.travel_multiplier[k].copy() for k in keys},
        border_delay_h={k: master.border_delay_h[k].copy() for k in expected.border_delay_h},
        arc_border_event=expected.arc_border_event, border_event_mean_h=expected.border_event_mean_h)
    require(all(np.array_equal(a, master.travel_multiplier[k]) for k, a in scenario.travel_multiplier.items())
            and all(np.array_equal(a, master.border_delay_h[k]) for k, a in scenario.border_delay_h.items()),
            '大小网络共有抽样数组不一致')
    return scenario

