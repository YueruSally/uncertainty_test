"""Full-budget labels using unchanged Base C/M trajectories and corrected I prefix."""
from bootstrap import *
import numpy as np
import baseline_uncertainty as base
from controller import ScreenController


def fixed_seed_count(population):
    seeds=int(round(population*base.FEASIBILITY_SEED_FRACTION))
    if base.FEASIBILITY_SEED_FRACTION>0 and seeds==0:seeds=1
    seeds=min(population,max(0,seeds));remaining=population-seeds
    return min(population,seeds+3*(max(1,remaining//6) if remaining else 0))


class FullBudgetController(ScreenController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.i_start_slot=fixed_seed_count(self.settings['population'])
        available=self.settings['population']-self.i_start_slot
        self.i_slots=set(np.linspace(self.i_start_slot,self.settings['population']-1,
                                    min(available,self.settings['states']['I']),dtype=int).tolist())
        self.fixed_slots_preserved=0

    def initial_individual_from_base(self,ind,batches,path_lib,max_paths=3,slot_index=None):
        if int(slot_index)<self.i_start_slot:
            self.slot=int(slot_index);self.fixed_slots_preserved+=1;return ind
        return super().initial_individual_from_base(ind,batches,path_lib,max_paths,slot_index)

    def _state(self,*args,**kwargs):
        pairs,row=super()._state(*args,**kwargs)
        row=progress_row(row,self.settings['progress_denominator'])
        return pairs,row

    def _audit(self,component,*args,**kwargs):
        before=len(self.feedback)
        super()._audit(component,*args,**kwargs)
        if component=='I' and len(self.feedback)>before:
            row=self.feedback[-1];old=row['phase']
            phase=min(2,int(3*(self.slot-self.i_start_slot)/max(1,self.settings['population']-1-self.i_start_slot)))
            self.phase_counts['I'][old]-=1;self.phase_counts['I'][phase]+=1;row['phase']=phase

    def summary(self):
        return {**super().summary(),'fixed_initial_slots_preserved':self.fixed_slots_preserved,
                'progress_denominator':self.settings['progress_denominator']}






