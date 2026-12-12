"""Prospective power under assumed paired discordance; never reads confirmation labels."""
import argparse
import json
import numpy as np
from scipy.stats import beta, binom

def power(n, win, loss, comparisons=3, margin=.01):
    if type(n) is not int or n<1 or not 0<=win<=1 or not 0<=loss<=1 or win+loss>1 or comparisons<1 or not 0<margin<1:
        raise ValueError("Invalid planning assumptions")
    alpha=.05/(2*comparisons)
    # Truncate only the upper loss tail; omitted probability <= 1e-10.
    losses=np.arange(int(binom.ppf(1-1e-10,n,loss))+1)
    upper=np.where(losses==n,1,beta.ppf(1-alpha,losses+1,n-losses))
    # Find smallest wins with exact lower bound >= upper - margin.
    lo=np.zeros(len(losses),dtype=int)
    hi=np.full(len(losses),n+1,dtype=int)
    while np.any(lo<hi):
        mid=(lo+hi)//2
        lower=np.where(mid==0,0,beta.ppf(alpha,mid,n-mid+1))
        ok=(mid<=n)&(lower>=upper-margin)
        active=lo<hi
        hi=np.where(active & ok,mid,hi)
        lo=np.where(active & ~ok,mid+1,lo)
    conditional=win/(1-loss) if loss<1 else 0
    return float(np.sum(binom.pmf(losses,n,loss)*binom.sf(lo-1,n-losses,conditional)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comparisons",type=int,default=3)
    a=p.parse_args()
    scenarios=[("development_optimistic",.046,.028),("equal_low_discordance",.01,.01),("equal_moderate_discordance",.037,.037),("equal_high_discordance",.075,.075)]
    print(json.dumps({"assumptions_only":True,"comparisons":a.comparisons,"margin_pp":1,"rows":[{"scenario":name,"win":w,"loss":l,"n":n,"power":power(n,w,l,a.comparisons)} for name,w,l in scenarios for n in (528,2000,5000,10000,20000,40000)]},indent=2))
if __name__=="__main__":main()
