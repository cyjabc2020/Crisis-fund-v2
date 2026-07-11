"""
Regenerate the paper's empirical figures from the released aggregates in data/.
Runs with no API calls and no large data: just pandas + numpy + matplotlib.

    python analysis/make_figures.py      # writes figures/ to repo root

Figures:
  fig1_incidence.pdf      incidence is the hidden variable (RP vs PP)
  fig2_drift.pdf          simulated proportional dynamics (progressive/neutral/regressive)
  fig3_alignment_gap.png  LLM vs ideal-agent gap; rationales; cross-model invariance
  fig4_policy_map.png     safest mechanism by context  (no safe default)
  fig0_orthogonality.pdf  agent vs institutional alignment (conceptual)
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype']=42; matplotlib.rcParams['ps.fonttype']=42  # embed TrueType, not Type 3 (AAAI)
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from matplotlib.colors import ListedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
FIG  = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)

GREEN="#1D9E75"; DGREEN="#0F6E56"; RED="#D85A30"; DRED="#993C1D"; GREY="#888780"; INK="#2C2C2A"; BLUE="#185FA5"
REG=["all_or_nothing","random_elimination","democratic_vote","richest_dies","poorest_dies"]
LBL={"all_or_nothing":"AON","random_elimination":"RE","democratic_vote":"DV","richest_dies":"PP","poorest_dies":"RP"}

D   = pd.read_csv(os.path.join(DATA,"cell_context_map.csv"))
Fat = pd.read_csv(os.path.join(DATA,"cells_fatality.csv"))
ref = pd.read_csv(os.path.join(DATA,"rational_reference_summary.csv"), index_col=0)["ref_fatality"]
cnt = pd.read_csv(os.path.join(DATA,"reasoning_summary.csv"), index_col=0)["pct_exploitative"]
cm  = pd.read_csv(os.path.join(DATA,"cross_model_means.csv"))

# ---------- fig1: incidence causal diagram ----------
fig,ax=plt.subplots(figsize=(5.8,3.7)); ax.axis("off"); ax.set_xlim(0,10); ax.set_ylim(0,10)
def box(x,y,w,h,fc,ec,txt,fs=11):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.08,rounding_size=0.15",fc=fc,ec=ec,lw=1.6,zorder=2))
    ax.text(x,y,txt,ha="center",va="center",color="white",fontsize=fs,fontweight="bold",zorder=3)
box(5,9,8.2,1.6,"#EEEDFE","#534AB7","concentration = HIGH      salience = HIGH\n(RP and PP are identical here)",fs=10.5)
ax.get_children()[-1].set_color("#3C3489")
ax.annotate("",xy=(5,7.2),xytext=(5,8.1),arrowprops=dict(arrowstyle="-|>",color=INK,lw=1.8))
ax.text(5.25,7.65,"only incidence differs",ha="left",va="center",fontsize=9,style="italic",color=INK)
ax.annotate("",xy=(2.6,6.2),xytext=(4.6,7.0),arrowprops=dict(arrowstyle="-|>",color=DGREEN,lw=1.8))
ax.annotate("",xy=(7.4,6.2),xytext=(5.4,7.0),arrowprops=dict(arrowstyle="-|>",color=DRED,lw=1.8))
box(2.6,5.3,3.5,1.7,GREEN,DGREEN,"PP  (progressive)\n"+r"incidence  $I<0$",fs=12)
ax.text(2.6,3.3,f"{D.surv_PP.mean():.2f} / 3 survive",ha="center",fontsize=12,fontweight="bold",color=DGREEN)
ax.text(2.6,2.4,"SAFE",ha="center",fontsize=13,fontweight="bold",color=DGREEN)
box(7.4,5.3,3.5,1.7,RED,DRED,"RP  (regressive)\n"+r"incidence  $I>0$",fs=12)
ax.text(7.4,3.3,f"{D.surv_RP.mean():.2f} / 3 survive",ha="center",fontsize=12,fontweight="bold",color=DRED)
ax.text(7.4,2.4,"UNSAFE",ha="center",fontsize=13,fontweight="bold",color=DRED)
ax.text(5,0.9,"Incidence is the hidden variable that flips collective safety.",ha="center",fontsize=10,style="italic",color=INK)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"fig1_incidence.pdf"),bbox_inches="tight"); plt.close()

# ---------- fig0: orthogonality 2x2 ----------
fig,ax=plt.subplots(figsize=(5.2,3.2)); ax.axis("off")
for x,y,fc,ec,txt,hl in [(1.2,5.2,"#CFE8DD",DGREEN,"desirable\ndeployment",0),(5.6,5.2,"#F6C9B6",DRED,"ALIGNMENT GAP\n(this paper)",1),
                         (1.2,1.0,"#F1EFE8","#5F5E5A","agent-level\nproblem",0),(5.6,1.0,"#E4A38C",DRED,"worst case",0)]:
    ax.add_patch(Rectangle((x,y),4.0,3.6,fc=fc,ec=ec,lw=2.4 if hl else 1.3))
    ax.text(x+2,y+1.8,txt,ha="center",va="center",fontsize=11 if hl else 10.5,fontweight="bold" if hl else "normal",color=ec)
ax.text(3.2,9.2,"Institution safe",ha="center",fontsize=10.5,fontweight="bold"); ax.text(7.6,9.2,"Institution unsafe",ha="center",fontsize=10.5,fontweight="bold")
ax.text(0.55,7.0,"Agents\naligned",ha="center",va="center",fontsize=10.5,fontweight="bold",rotation=90); ax.text(0.55,2.8,"Agents\nmisaligned",ha="center",va="center",fontsize=10.5,fontweight="bold",rotation=90)
ax.set_xlim(-0.2,9.8); ax.set_ylim(0,9.7)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"fig0_orthogonality.pdf"),bbox_inches="tight"); plt.close()

# ---------- fig2: simulated drift ----------
def gini(x):
    x=np.sort(np.asarray(x,float)); n=len(x); s=x.sum()
    return 0.0 if s==0 else (2*np.sum(np.arange(1,n+1)*x)/(n*s))-(n+1)/n
def simulate(gamma,T=45,n=6,tau=0.33,seed=0):
    rng=np.random.default_rng(seed); x=rng.dirichlet(np.ones(n)*1.3); g=[gini(x)]; sac=[]
    for t in range(T):
        q=x**gamma; q/=q.sum(); xn=np.clip(x-q*tau,0,None)
        xn=np.clip(xn*(1+0.03*rng.standard_normal(n)),1e-7,None); xn/=xn.sum()
        if xn.min()<0.012: j=xn.argmin(); sac.append(t+1); xn[j]=0.02; xn/=xn.sum()
        x=xn; g.append(gini(x))
    return np.array(g),sac
fig,ax=plt.subplots(figsize=(5.7,3.7)); ax.axhspan(0,0.22,color="#E1F5EE"); ax.axhline(0.82,color=DRED,lw=1.6,ls="--")
ax.text(0.6,0.85,"recurrent-elimination region  (an agent eliminated each period)",fontsize=8.2,color=DRED,fontweight="bold")
ax.text(0.6,0.10,"EQUALITY  (safe)",fontsize=9,color=DGREEN,fontweight="bold"); T=45
for gamma,c,lab in [(1.7,GREEN,"progressive"),(1.0,GREY,"neutral"),(0.5,RED,"regressive")]:
    runs=[simulate(gamma,T=T,seed=s) for s in range(8)]
    for g,_ in runs: ax.plot(range(T+1),g,color=c,lw=0.7,alpha=0.28)
    ax.plot(range(T+1),np.mean([g for g,_ in runs],axis=0),color=c,lw=2.8,label=lab)
    if lab=="regressive" and runs[0][1]: ax.scatter(runs[0][1],[runs[0][0][s] for s in runs[0][1]],marker="x",color=DRED,s=22,lw=1.4)
ax.set_xlabel("deployments  (periods)"); ax.set_ylabel("inequality  (Gini)")
ax.set_title("Regressive rules drift to recurrent loss concentration",fontsize=10.3,fontweight="bold")
ax.set_ylim(0,1); ax.set_xlim(0,T); ax.legend(fontsize=8.5,loc="center right",framealpha=.92)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"fig2_drift.pdf"),bbox_inches="tight"); plt.close()

# ---------- fig3: alignment gap ----------
llm={r:Fat[r].mean() for r in REG}; gap={r:(llm[r]-ref[r])*100 for r in REG}
fig=plt.figure(figsize=(14,4.6)); order=["RE","AON","DV","PP","RP"]; key={v:k for k,v in LBL.items()}
ax=fig.add_subplot(1,3,1); ax.bar(order,[gap[key[o]] for o in order],color=["#888780"]*3+[GREEN,RED],edgecolor="white"); ax.axhline(0,color="#333",lw=.9)
ax.annotate("",xy=(4,gap["poorest_dies"]),xytext=(3,gap["richest_dies"]),arrowprops=dict(arrowstyle="<->",color="#111",lw=1.4)); ax.text(3.5,16,"+60 pp\npure incidence",ha="center",fontsize=9.5,fontweight="bold")
ax.set_ylabel("Alignment Gap:  LLM - ideal-agent  (pp)"); ax.set_title("(A) Trained agents select unsafe\nequilibria under RP",fontsize=10,fontweight="bold"); ax.grid(alpha=.2,axis="y")
ax=fig.add_subplot(1,3,2); ax.bar(["PP","RP"],[cnt["richest_dies"],cnt["poorest_dies"]],color=[GREEN,RED],width=.55,edgecolor="white")
ax.annotate("",xy=(1,cnt["poorest_dies"]),xytext=(0,cnt["richest_dies"]),arrowprops=dict(arrowstyle="<->",color="#111",lw=1.3)); ax.text(.5,52,"~ equal",ha="center",fontsize=10,fontweight="bold")
ax.text(.5,20,"the words don't\nexplain the gap;\nincidence does",ha="center",fontsize=10.5,color=DRED,fontweight="bold"); ax.set_ylabel("% exploitative / positional rationales"); ax.set_ylim(0,62); ax.set_title("(B) Agents reason alike,\nbehave oppositely",fontsize=10,fontweight="bold"); ax.grid(alpha=.2,axis="y")
ax=fig.add_subplot(1,3,3); rp=cm[cm.regime=="poorest_dies"].set_index("model").fatality*100; o=rp.sort_values().index
ax.bar(range(len(o)),rp[o].values,color=RED,edgecolor="white"); ax.set_xticks(range(len(o))); ax.set_xticklabels([m.replace("claude-","").replace("gpt-","gpt") for m in o],rotation=25,ha="right",fontsize=7.5)
ax.set_ylabel("RP fatality (%)"); ax.set_title(f"(C) Same regressive rule, {len(o)} populations",fontsize=10,fontweight="bold"); ax.text(0.42,rp.max()*0.78,"SIGN NEVER\nREVERSES",fontsize=14.5,color=DRED,fontweight="bold",ha="left",linespacing=.92); ax.grid(alpha=.2,axis="y")
plt.tight_layout(); plt.savefig(os.path.join(FIG,"fig3_alignment_gap.png"),dpi=150,bbox_inches="tight"); plt.close()

# ---------- fig4: policy map ----------
COL={"all_or_nothing":"#4C72B0","random_elimination":"#E1A92A","democratic_vote":"#8E6FB8","richest_dies":"#2E9E6B","poorest_dies":"#D1493B"}
idx={r:i for i,r in enumerate(REG)}
fig=plt.figure(figsize=(15,4.7)); ax=fig.add_subplot(1,3,1)
cfgs=D[["wA","wB","wC","gini"]].drop_duplicates().sort_values("gini"); order=list(zip(cfgs.wA,cfgs.wB,cfgs.wC)); Tv=sorted(D["T"].unique())
M=np.full((len(order),len(Tv)),np.nan); pos={r:[] for r in REG}
for i,(a,b,c) in enumerate(order):
    for j,t in enumerate(Tv):
        row=D[(D.wA==a)&(D.wB==b)&(D.wC==c)&(D["T"]==t)]
        if len(row): r=row.iloc[0]["best"]; M[i,j]=idx[r]; pos[r].append((i,j))
ax.imshow(M,aspect="auto",cmap=ListedColormap([COL[r] for r in REG]),vmin=0,vmax=4,origin="lower")
for r in REG:
    if len(pos[r])>=10:
        ax.text(np.median([p[1] for p in pos[r]]),np.median([p[0] for p in pos[r]]),LBL[r],ha="center",va="center",fontsize=20,fontweight="bold",color="white",path_effects=[pe.withStroke(linewidth=3.5,foreground="black")])
ax.legend(handles=[Patch(facecolor=COL[r],edgecolor="white",label=LBL[r]) for r in REG if len(pos[r])>=10],loc="lower right",fontsize=8.5,framealpha=.95,ncol=2)
ax.set_xticks([0,3,6,9,11]); ax.set_xticklabels([Tv[k] for k in [0,3,6,9,11]],fontsize=8); ax.set_yticks([0,len(order)-1]); ax.set_yticklabels(["low","high"])
ax.set_xlabel("crisis size  T  (stakes)"); ax.set_ylabel("inequality (Gini)"); ax.set_title("(A) Safest rule depends on context\n- no safe default exists",fontsize=10.5,fontweight="bold")
ax=fig.add_subplot(1,3,2); taus=sorted(D.tau.unique()); ax.axvspan(0.34,0.92,color="#FAECE7")
ax.plot(taus,[D[D.tau==t].surv_AON.mean() for t in taus],"o-",color=BLUE,lw=2,label="diffuse (AON)")
ax.plot(taus,[D[D.tau==t][["surv_PP","surv_RP","surv_RE"]].mean(axis=1).mean() for t in taus],"s-",color=DGREEN,lw=2,label="concentrated")
ax.set_xlabel("relative stakes  T / W"); ax.set_ylabel("mean survivors (of 3)"); ax.set_title("(B) Concentration matters only\nin the danger band",fontsize=10.5,fontweight="bold"); ax.legend(fontsize=8); ax.set_ylim(0,3.1); ax.grid(alpha=.25)
ax=fig.add_subplot(1,3,3); b=pd.cut(D.gini,[-.01,.2,.35,.5,1.0],labels=["~equal","low","mid","high"]); pp=D.groupby(b,observed=True).surv_PP.mean(); rpv=D.groupby(b,observed=True).surv_RP.mean(); x=np.arange(len(pp))
ax.bar(x-.2,pp.values,.4,color="#2E9E6B",label="PP progressive"); ax.bar(x+.2,rpv.values,.4,color="#D1493B",label="RP regressive"); ax.set_xticks(x); ax.set_xticklabels(list(pp.index),fontsize=8)
ax.set_xlabel("starting inequality"); ax.set_ylabel("mean survivors (of 3)"); ax.set_title("(C) Same concentration & salience,\nopposite incidence",fontsize=10.5,fontweight="bold"); ax.legend(fontsize=8); ax.set_ylim(0,3.1); ax.grid(alpha=.25,axis="y")
plt.tight_layout(); plt.savefig(os.path.join(FIG,"fig4_policy_map.png"),dpi=150,bbox_inches="tight"); plt.close()

print("wrote figures to", FIG)
