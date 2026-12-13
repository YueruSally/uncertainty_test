"""Same frozen engine and models, with isolated component hooks and saved fronts."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'joint_icm_multiscale_terminal_v1'))
from bridge import *
from search import JointController
from controller import ScreenController
from policy import TerminalPolicy
from transformer_ppo.episode import run_episode,_optimisation_vector
from transformer_ppo.archive import nondominated
import baseline_uncertainty as base
from copy import deepcopy
import resource
import socket
import time

SINGLES = ('I_RULE','I_LEARN','C_RULE','C_LEARN','M_RULE','M_LEARN')
ARMS = ('BASE',)+SINGLES+('ICM_HEURISTIC','ICM_INDEPENDENT','ICM_SHARED_SUPERVISED','ICM_TERMINAL_PPO')


def enabled_components(arm):
    if arm == 'BASE': return ()
    if arm in SINGLES: return (arm[0],)
    if arm in ARMS: return tuple('ICM')
    raise ValueError('Unknown method: '+arm)


class BudgetController(JointController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        active=enabled_components(self.arm)
        self.controls_initialization='I' in active
        self.controls_crossover='C' in active
        self.controls_mutation='M' in active
        self.budget_fronts=[]

    def process_crossover_pair(self,*args,**kwargs):
        if self.arm in ('C_RULE','C_LEARN'):
            # Isolated C deploys exactly its supervised unit: C + Base mutation.
            return ScreenController.process_crossover_pair(self,*args,**kwargs)
        return super().process_crossover_pair(*args,**kwargs)

    def evaluate(self,*args,**kwargs):
        before=len(self.checkpoints)
        value=super().evaluate(*args,**kwargs)
        if len(self.checkpoints)>before:
            candidates=deepcopy(self.population+self.pending_children)
            selected=base.nsga2_environmental_selection(candidates,min(len(candidates),self.settings['population']))
            self.budget_fronts.append(dict(evaluation=self.evaluations,actual_evaluations=self.evaluations,
                hv=self.checkpoints[-1]['hv'],front_raw=nondominated([list(x.objectives) for x in selected if x.feasible]),
                controller_seconds=time.perf_counter()-self.start,
                definition='read-only environmental selection over evaluated population and pending children'))
        return value


