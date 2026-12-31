"""lines.py RUN_DIR: the daily lines of ln p_s against their neighbourhood in the spectrum; the strongest wind's place; season repeat."""
import sys,glob,numpy as np
D=sys.argv[1]; st=[s for s in sorted(int(p[-11:-4]) for p in glob.glob(D+"/states/state-s*.npy")) if s%80==0]; st=st[-(len(st)//6*6):]
X=np.stack([np.load(f"{D}/states/state-s{s:07d}.npy",mmap_mode="r")[75] for s in st]); n=len(X); h=np.hanning(n); share=np.where(np.arange(23)==0,1,2)/(4*np.pi)
X=X-(h[:,None,None]*X).sum(0)/h.sum(); P=(np.abs(np.fft.fft(X*h[:,None,None],axis=0))**2*share).sum((1,2)); f=np.fft.fftfreq(n,1/6)
fr=f[1:n//2]; S=P[1:n//2]+P[:n//2:-1]; N=n/6
print("states",n,"sols",N,"frequency spacing 1/sol",1/N)
for q in (1,2):
    near=np.abs(fr-q)<2.5/N; side=(np.abs(fr-q)>10/N)&(np.abs(fr-q)<.1); print(q,"per sol: peak / median within 0.1 per sol",S[near].max()/np.median(S[side]), "peak at",fr[near][S[near].argmax()])
o=np.argsort(S[(fr>.05)&(fr<.95)])[::-1][:5]; print("strongest weather periods, sols",1/fr[(fr>.05)&(fr<.95)][o]); 
b=(fr>.12)&(fr<.22); print("bump",1/fr[b][0],1/fr[b][-1],"share of variance: seasonal <0.02",S[fr<.02].sum()/S.sum()," 0.02-0.9",S[(fr>.02)&(fr<.9)].sum()/S.sum()," 1 per sol",S[np.abs(fr-1)<2.5/N].sum()/S.sum()," 2 per sol",S[np.abs(fr-2)<2.5/N].sum()/S.sum())
