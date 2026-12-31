"""tides.py RUN_DIR [FIRST_STEP LAST_STEP]: how strong the daily (1/sol) and twice-daily lines are in the saved states, and the migrating tide in p_s."""
import sys, glob, pathlib, numpy as np
D=pathlib.Path(sys.argv[1]); lo,hi=(int(x) for x in sys.argv[2:4]) if len(sys.argv)>3 else (0,10**9)
P=[(int(p.stem[7:]),p) for p in sorted(D.glob("states/state-s*.npy"))]; P=[(s,p) for s,p in P if lo<=s<=hi and s%80==0]
n=len(P)//6*6; P=P[-n:]; assert all(b[0]-a[0]==80 for a,b in zip(P,P[1:]))
X=np.stack([np.load(p)[[*range(50,75),75]] for _,p in P])                 # T levels 0..24, ln p_s : (time,26,23,23), exact lm coefficients
t=np.arange(n)/6.0; w=np.hanning(n); w/=w.sum()
def line(f): return np.tensordot(w*np.exp(-2j*np.pi*f*t),X,(0,0)), np.tensordot(w*np.exp(2j*np.pi*f*t),X,(0,0))
share=np.where(np.arange(23)==0,1,2)/(4*np.pi)
mean=np.tensordot(w,X,(0,0)); var=(np.abs(X-mean)**2*w[:,None,None,None]).sum(0)
def ms(a): return (np.abs(a)**2*share).sum((-2,-1))
print(f"{n} states, sols {P[0][0]/480:.1f} to {P[-1][0]/480:.1f}")
total=(var*share).sum((-2,-1))
for name,f in (("1 per sol",1.0),("2 per sol",2.0),("0.5 per sol (between the lines)",.5),("1.5 per sol (between the lines)",1.5)):
    a,b=line(f); s=ms(a)+ms(b)
    # rms over the sphere of the sinusoid at this frequency
    print(f"{name:32s} rms T [K] at levels 2, 12, 20, 24: "+"  ".join(f"{np.sqrt(s[k]):.3f}" for k in (2,12,20,24))+f" | ln p_s: {100*np.sqrt(s[25]):.4f} %")
print("rms of all variation, same levels [K]: "+"  ".join(f"{np.sqrt(total[k]):.2f}" for k in (2,12,20,24))+f" | ln p_s {100*np.sqrt(total[25]):.3f} %")
