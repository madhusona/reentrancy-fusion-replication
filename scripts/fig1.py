"""Figure 1 for EMSE: 174 mm wide, all lettering 8 pt (Arial metrics), vector output."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
plt.rcParams.update({"font.family": "Liberation Sans", "ps.fonttype": 42, "pdf.fonttype": 42})
FS = 8
W = 174 / 25.4                      # 6.85 in
LEFT, RIGHT = 0.42, W - 0.04        # content area (left strip holds row labels)
LW = 0.6
DASH = (0, (3, 2))

# rows: (bottom, height)
E = (0.05, 0.58)
D = (0.93, 0.62)
C = (1.90, 0.62)
B = (2.87, 0.62)
A = (3.84, 0.40)
H = A[0] + A[1] + 0.05

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x0, x1, row, text, dashed=False, bold=False):
    y0, h = row
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="white", ec="black", lw=LW, ls=DASH if dashed else "solid"))
    ax.text((x0 + x1) / 2, y0 + h / 2, text, ha="center", va="center", fontsize=FS,
            fontweight="bold" if bold else "normal", linespacing=1.1)


def line(x0, y0, x1, y1, dashed=False):
    ax.plot([x0, x1], [y0, y1], color="black", lw=LW, ls=DASH if dashed else "solid",
            solid_capstyle="butt")


def arrow(x0, y0, x1, y1, dashed=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=LW, color="black",
                                ls=DASH if dashed else "solid", shrinkA=0, shrinkB=0))


def columns(n, width):
    gap = (RIGHT - LEFT - n * width) / (n - 1)
    return [(LEFT + i * (width + gap), LEFT + i * (width + gap) + width) for i in range(n)]


def row_label(row, text):
    y0, h = row
    ax.text(0.2, y0 + h / 2, text, rotation=90, ha="center", va="center", fontsize=FS,
            fontweight="bold", linespacing=1.0)


def top(row):
    return row[0] + row[1]


# ---------------------------------------------------------------- row A
box(1.85, 3.05, A, "Smart contract")
box(3.45, 4.75, A, "Bytecode and CFG")
arrow(3.05, A[0] + A[1] / 2, 3.45, A[0] + A[1] / 2)
ax.add_patch(FancyBboxPatch((5.35, A[0] + 0.1), 0.28, 0.2, boxstyle="round,pad=0,rounding_size=0.03",
                            fc="white", ec="black", lw=LW, ls=DASH))
ax.text(5.70, A[0] + A[1] / 2, "control added in\nthis study", ha="left", va="center", fontsize=FS,
        linespacing=1.0)

# ---------------------------------------------------------------- row B: embedding views
views = ["Bytecode\nembedding\n(CodeBERT, 128-D)", "CFG\nembedding\n(CodeBERT, 128-D)",
         "CFG\nstructure\n(DeepWalk, 64-D)", "DFG\nembedding\n(Node2Vec, 128-D)",
         "Reentrancy-\npattern flag\n(1 bit)"]
bcols = columns(5, 1.20)
for (x0, x1), t in zip(bcols, views):
    box(x0, x1, B, t)
row_label(B, "Embedding\nviews")
bus_ab = (A[0] + top(B)) / 2
bx = [(x0 + x1) / 2 for x0, x1 in bcols]
line(4.10, A[0], 4.10, bus_ab)
line(bx[0], bus_ab, bx[-1], bus_ab)
for x in bx:
    arrow(x, bus_ab, x, top(B))

# ---------------------------------------------------------------- row C: fused inputs
inputs = [("CodeBERT\nonly\n(128-D)", True), ("Base\n(192-D)", False), ("Combined\n(320-D)", False),
          ("Combined\n+ flag\n(321-D)", True), ("Full\n(449-D)", False), ("Full\nw/o flag\n(448-D)", True),
          ("Full,\npermuted\nflag (449-D)", True), ("Flag-only\nrule", True)]
ccols = columns(8, 0.74)
for (x0, x1), (t, d) in zip(ccols, inputs):
    box(x0, x1, C, t, dashed=d)
row_label(C, "Fused\ninputs")
cx = [(x0 + x1) / 2 for x0, x1 in ccols]
bus_bc = (B[0] + top(C)) / 2
flag_solid_x = bcols[4][0] + 0.35
for x in bx[:4] + [flag_solid_x]:
    line(x, B[0], x, bus_bc)
line(min(bx[0], cx[0]), bus_bc, max(flag_solid_x, cx[6]), bus_bc)
for x in cx[:7]:
    arrow(x, bus_bc, x, top(C))
flag_dash_x = cx[7]
arrow(flag_dash_x, B[0], flag_dash_x, top(C), dashed=True)

# ---------------------------------------------------------------- row D: classifiers
span0, span1 = ccols[0][0], ccols[6][1]
dw = 1.55
centers = [span0 + (span1 - span0) * f for f in (1 / 6, 1 / 2, 5 / 6)]
classifiers = [("GCN\n(3 graph convolution\nlayers)", False), ("GAT\n(2 graph attention\nlayers)", False),
               ("MLP baseline\n(one vector per\ncontract, no edges)", True)]
for c, (t, d) in zip(centers, classifiers):
    box(c - dw / 2, c + dw / 2, D, t, dashed=d)
row_label(D, "Classifiers")
bus_cd = (C[0] + top(D)) / 2
for x in cx[:7]:
    line(x, C[0], x, bus_cd)
line(min(cx[0], centers[0]), bus_cd, max(cx[6], centers[-1]), bus_cd)
for c in centers:
    arrow(c, bus_cd, c, top(D))

# ---------------------------------------------------------------- row E: evaluation
box(LEFT, RIGHT, E, "Evaluation: 10 × 5 repeated stratified group cross-validation (identical bytecode never split), PCA fitted per fold\n"
                    "Nadeau–Bengio corrected tests with Holm adjustment and TOST equivalence; AUROC and macro-F1\n"
                    "Edge ablation (CFG edges removed or rewired at test time); repeat on deduplicated data")
for c in centers:
    arrow(c, D[0], c, top(E))
arrow(cx[7], C[0], cx[7], top(E), dashed=True)

fig.savefig(OUT + ".eps", format="eps")
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=1200)
print("saved", OUT, f"{W * 25.4:.0f} x {H * 25.4:.0f} mm")
