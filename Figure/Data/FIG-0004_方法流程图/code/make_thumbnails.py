"""Export the real-data thumbnails that FIG-0004 embeds inside its white cards.

Nothing here produces a reported number. This script only re-runs the C1 (Burgers,
seed 0) teacher + distillation so the schematic can show the actual objects the
method operates on: the training set, the |W| matrix that HAC is applied to, and the
output spectrum whose modal support S-RM keeps. Field curves (truth / teacher /
plain / structured) are taken from the frozen FIG-0005 export so the schematic and
the field-map figure cannot disagree.

Run with the sem_pinn venv from the project root:
  /Users/gyh/.workbuddy/sem_pinn_venv/bin/python \
      "Figure/Data/FIG-0004_方法流程图/code/make_thumbnails.py"
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.hierarchy import leaves_list, linkage

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parents[2]
sys.path.insert(0, str(BASE))

from method import common as C          # noqa: E402
from method.cases import CASES          # noqa: E402

OUT = HERE / "data" / "fig4_thumbnails.npz"
FIELD = BASE / "Figure" / "Data" / "FIG-0005_field_maps" / "data" / "C1.npz"

# ---- frozen field curves (same seed as the reported C1 numbers) ----
fld = np.load(FIELD)
x_grid = fld["x"]
truth = fld["truth"]
teacher_field = fld["teacher"]
plain = fld["plain"]
struct = fld["struct"]
X_train = fld["X"]
Y_train = fld["Y"]

# ---- re-run the C1 teacher + distilled student to expose the internals ----
X, Y, Xt, Yt, X2, Y2, meta = CASES["C1"]()

torch.manual_seed(0)
teacher = C.MLP1D(width=64)
C.fit(teacher, X, Y, epochs=500, lr=3e-3, batch=32, seed=0)

torch.manual_seed(1)
student = C.MLP1D(width=32)
C.distill(teacher, student, X, epochs=250, seed=1)

repro = float(np.max(np.abs(C.predict_np(teacher, x_grid) - teacher_field)))

# |W| of the hidden-to-hidden layer, rows and columns ordered by HAC so the
# block structure the clustering is meant to find becomes visible
W = np.abs(student.net[2].weight.detach().cpu().numpy())
order = leaves_list(linkage(W, method="average", metric="euclidean"))
W_sorted = W[np.ix_(order, order)]

# output spectrum of the same student; support = HAC(k=2) on the magnitudes
g = np.linspace(-1, 1, 256, endpoint=False)
coef = np.abs(np.fft.rfft(C.predict_np(student, g)))
mag = coef[1:33]                       # modes 1..32, DC dropped
support = C.hac_labels(mag, k=2)

OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    OUT,
    x_grid=x_grid, truth=truth, teacher_field=teacher_field,
    plain=plain, struct=struct, X_train=X_train, Y_train=Y_train,
    W_sorted=W_sorted, modes=np.arange(1, 33), mag=mag, support=support,
    repro_error=repro,
)

print(f"wrote {OUT.relative_to(BASE)}")
print(f"  |W| {W_sorted.shape}, spectrum {mag.shape}, "
      f"support {int(support.sum())}/{len(support)} modes")
print(f"  teacher reproduction vs frozen FIG-0005 curve: max|diff| = {repro:.3e}")
