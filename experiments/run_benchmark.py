from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from bayesopt.experiment import run_suite
def main():
    results,summary=run_suite(seeds=20,noise_std=.05,initial_points=10,total_budget=40)
    out=ROOT/"results"; out.mkdir(exist_ok=True); results.to_csv(out/"benchmark_results.csv",index=False); summary.to_csv(out/"benchmark_summary.csv",index=False)
    print(summary.groupby("method")[["final_regret","final_best_true"]].mean())
if __name__=="__main__": main()
