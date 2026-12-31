"""Figure 1. Model-level acceptance and residue-level rejection at tau=0.8."""
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "STIXGeneral", "pdf.fonttype": 42, "font.size": 10, "mathtext.fontset": "stix"})
fig, (pool, sites) = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
ink, blue, rust = "#233443", "#146680", "#984622"
for ax in (pool, sites):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

pool.set_title("A   Two fits to the same representative", loc="left", fontsize=10)
pool.text(.5, .89, r"$D=\sqrt{1-T^*}$", ha="center", fontsize=13)
X, P, Y = (.16,.34), (.50,.70), (.84,.34)
pool.plot(*zip(X, P, Y), color=blue, lw=2)
pool.plot(*zip(X, Y), color=blue, lw=1.4, ls="--")
for (x, y), name, offset in [(X,"X",-.08), (P,"P",.07), (Y,"Y",.07)]:
    pool.plot(x, y, "o", color=blue, ms=6)
    pool.text(x+offset, y, f"${name}$", va="center", ha="center")
for x, model in [(.20, "X"), (.81, "Y")]:
    pool.text(x, .69, rf"$T^*({model},P)\geq 0.95$", ha="center")
    pool.text(x, .60, rf"$D({model},P)\leq\sqrt{{0.05}}$", ha="center", fontsize=9)
pool.text(.48,.21,r"$D(X,Y)\leq 2\sqrt{0.05}$",ha="center")
pool.text(.48,.06,r"Accept  $T^*(X,Y)\geq 0.8$",ha="center",color=blue)
sites.set_title("B   Compare the same residues in two models", loc="left", fontsize=10)
sites.text(.5,.87,"Residue pair",ha="center")
for center, label in [(.37,"(1, 2)"), (.76,"(3, 4)")]:
    sites.text(center,.75,label,ha="center")
sites.plot([.01,.99],[.51,.51], color=".65", lw=.85, ls=(0,(3,3)))
for y, name, lengths in [(.62,"X",(3,2)), (.36,"Z",(5,4))]:
    sites.text(.01,y,f"Model ${name}$",va="center",fontsize=9)
    for center,length in zip((.37,.76),lengths):
        width=.068*length
        sites.plot([center-width/2,center+width/2],[y,y],"-o",lw=1.5,ms=3.5,color=ink)
        sites.text(center,y+.035,rf"${length}d$",ha="center",va="bottom")
sites.text(.51,.20,r"Each residue pair scores $<1.21$ out of $2$",ha="center")
sites.text(.51,.06,r"Reject  $T^*(X,Z)<(1.21+1.21)/4<0.8$",ha="center",color=rust)
fig.savefig(Path(__file__).resolve().parents[1] / "paper/archive/screening-overview.pdf")
