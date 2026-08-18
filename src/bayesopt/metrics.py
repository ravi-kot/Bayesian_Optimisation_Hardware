import numpy as np
def simple_regret(best_true,optimum): return np.maximum(optimum-np.asarray(best_true,dtype=float),0.)
def evaluations_to_fraction(best_true,optimum,fraction=.95):
    if not 0.<fraction<=1.: raise ValueError("fraction must lie in (0, 1].")
    hits=np.flatnonzero(np.asarray(best_true)>=fraction*optimum)
    return int(hits[0]+1) if len(hits) else None
