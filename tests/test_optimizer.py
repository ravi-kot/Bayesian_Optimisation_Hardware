import numpy as np
from bayesopt.objectives import NoisyObjective,hartmann6
from bayesopt.optimizer import run_bayesian_optimization,run_random_search,run_sobol_search
def test_ei_respects_budget_and_bounds():
    t=run_bayesian_optimization(NoisyObjective(hartmann6,.01,1),"ei",initial_points=4,total_budget=8,candidate_pool=128,seed=1); assert t.x.shape==(8,6) and np.all((t.x>=0)&(t.x<=1))
def test_best_true_is_monotonic():
    t=run_bayesian_optimization(NoisyObjective(hartmann6,.01,2),"ucb",initial_points=4,total_budget=8,candidate_pool=128,seed=2); assert np.all(np.diff(t.cumulative_best_true)>=-1e-12)
def test_baselines_respect_budget():
    a=run_random_search(NoisyObjective(hartmann6,0.,3),total_budget=9,seed=3); b=run_sobol_search(NoisyObjective(hartmann6,0.,3),total_budget=9,seed=3); assert len(a.true_y)==len(b.true_y)==9
def test_optimizer_reproducibility():
    k=dict(initial_points=4,total_budget=8,candidate_pool=128,seed=7); a=run_bayesian_optimization(NoisyObjective(hartmann6,.02,7),"ei",**k); b=run_bayesian_optimization(NoisyObjective(hartmann6,.02,7),"ei",**k); assert np.allclose(a.x,b.x) and np.allclose(a.observed_y,b.observed_y)
