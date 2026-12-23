import csv, json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from labels import CAT2GROUP, CLASSES
from features import load_wav, feats

ROOT = "/workspace/forgehacks/data/ESC-50-master"
rows = [r for r in csv.DictReader(open(f"{ROOT}/meta/esc50.csv")) if r["category"] in CAT2GROUP]
X, y, folds, names = [], [], [], []
for i, r in enumerate(rows):
    x = load_wav(f"{ROOT}/audio/{r['filename']}")
    X.append(feats(x)); y.append(CLASSES.index(CAT2GROUP[r["category"]]))
    folds.append(int(r["fold"])); names.append(r["filename"])
    if i % 250 == 0: print(i, flush=True)
np.savez_compressed("out/dataset.npz", X=np.array(X), y=np.array(y), folds=np.array(folds), names=np.array(names))
print("saved", np.array(X).shape)
