"""Closed-loop Bayesian optimization and non-adaptive baselines."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .acquisition import expected_improvement,upper_confidence_bound
from .sampling import random_points,sobol_points
from .surrogate import GaussianProcessSurrogate
@dataclass
class OptimizationTrace:
    method:str; x:np.ndarray; observed_y:np.ndarray; true_y:np.ndarray; selection_time_s:np.ndarray
    @property
    def cumulative_best_true(self): return np.maximum.accumulate(self.true_y)
    @property
    def cumulative_best_observed(self): return np.maximum.accumulate(self.observed_y)
def run_bayesian_optimization(objective,method,*,dim=6,initial_points=10,total_budget=40,candidate_pool=2048,xi=.01,beta=2.,seed=0):
    if initial_points<=0 or total_budget<=initial_points: raise ValueError("invalid evaluation budget")
    method_key=method.lower()
    if method_key not in {"ei","ucb"}: raise ValueError("method must be 'ei' or 'ucb'.")
    x=sobol_points(initial_points,dim,seed); observed=np.asarray(objective.observe(x)); true=np.asarray(objective.true(x)); times=np.zeros(initial_points)
    for step in range(initial_points,total_budget):
        start=perf_counter(); gp=GaussianProcessSurrogate(dim,objective.noise_std,seed+step).fit(x,observed)
        candidates=sobol_points(candidate_pool,dim,seed+10000+step); mean,std=gp.predict(candidates)
        scores=expected_improvement(mean,std,float(np.max(observed)),xi) if method_key=="ei" else upper_confidence_bound(mean,std,beta)
        next_x=candidates[int(np.argmax(scores))]; elapsed=perf_counter()-start
        x=np.vstack([x,next_x]); observed=np.append(observed,float(objective.observe(next_x))); true=np.append(true,float(objective.true(next_x))); times=np.append(times,elapsed)
    return OptimizationTrace("GP-EI" if method_key=="ei" else "GP-UCB",x,observed,true,times)
def run_random_search(objective,*,dim=6,total_budget=40,seed=0):
    x=random_points(total_budget,dim,seed); return OptimizationTrace("Random",x,np.asarray(objective.observe(x)),np.asarray(objective.true(x)),np.zeros(total_budget))
def run_sobol_search(objective,*,dim=6,total_budget=40,seed=0):
    x=sobol_points(total_budget,dim,seed); return OptimizationTrace("Sobol",x,np.asarray(objective.observe(x)),np.asarray(objective.true(x)),np.zeros(total_budget))
