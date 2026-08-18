import pandas as pd
from .metrics import evaluations_to_fraction,simple_regret
from .objectives import HARTMANN6_OPTIMUM,NoisyObjective,hartmann6
from .optimizer import run_bayesian_optimization,run_random_search,run_sobol_search
def run_suite(*,seeds=20,noise_std=.05,initial_points=10,total_budget=40,candidate_pool=2048):
    rows=[]; summaries=[]
    for seed in range(seeds):
        runners=[("Random",lambda obj:run_random_search(obj,total_budget=total_budget,seed=seed)),("Sobol",lambda obj:run_sobol_search(obj,total_budget=total_budget,seed=seed)),("GP-EI",lambda obj:run_bayesian_optimization(obj,"ei",initial_points=initial_points,total_budget=total_budget,candidate_pool=candidate_pool,seed=seed)),("GP-UCB",lambda obj:run_bayesian_optimization(obj,"ucb",initial_points=initial_points,total_budget=total_budget,candidate_pool=candidate_pool,seed=seed))]
        for method,runner in runners:
            obj=NoisyObjective(hartmann6,noise_std,1000+seed); trace=runner(obj); best=trace.cumulative_best_true; regret=simple_regret(best,HARTMANN6_OPTIMUM)
            for i in range(total_budget): rows.append({"seed":seed,"method":method,"evaluation":i+1,"best_true":best[i],"simple_regret":regret[i],"noise_std":noise_std})
            summaries.append({"seed":seed,"method":method,"final_best_true":best[-1],"final_regret":regret[-1],"evaluations_to_95pct":evaluations_to_fraction(best,HARTMANN6_OPTIMUM,.95),"noise_std":noise_std})
    return pd.DataFrame(rows),pd.DataFrame(summaries)
