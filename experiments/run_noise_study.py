from pathlib import Path
import sys,pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from bayesopt.experiment import run_suite
def main():
    summaries=[]
    for noise in (.01,.05,.10):
        _,summary=run_suite(seeds=6,noise_std=noise,initial_points=10,total_budget=40); summaries.append(summary)
    combined=pd.concat(summaries,ignore_index=True); out=ROOT/"results"; out.mkdir(exist_ok=True); combined.to_csv(out/"noise_summary.csv",index=False)
    print(combined.groupby(["noise_std","method"])["final_regret"].mean())
if __name__=="__main__": main()
