import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from labels import CLASSES
from train import standardize, train_mlp

d = np.load("out/dataset.npz", allow_pickle=True)
X, y = d["X"], d["y"]
mu, sd = X.mean(0), X.std(0)+1e-8
Xs = (X-mu)/sd
params = train_mlp(Xs, y, epochs=320)
W1, b1, W2, b2 = params
os.makedirs("web", exist_ok=True)
json.dump({"classes": CLASSES,
           "mean": mu.tolist(), "scale": sd.tolist(),
           "W1": W1.tolist(), "b1": b1.tolist(), "W2": W2.tolist(), "b2": b2.tolist()},
          open("web/model.json", "w"))
print("wrote web/model.json", W1.shape, W2.shape)
