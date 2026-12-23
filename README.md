# NoiseGuard

A browser-local occupational noise exposure meter that also tells you *what* is making the noise.

Built for **ForgeHacks December 2026**.

Most noise apps give you a number and stop. NoiseGuard computes the exposure that matters - the A-weighted
level, the running Leq and the 8-hour dose against NIOSH's 85 dBA criterion - and runs a small trained
classifier on the same audio to say whether the dose is coming from machinery, vehicles, alarms, people or
ambient sound. All of it on the device: no audio is uploaded, recorded to disk or sent anywhere.

## Why this and not a decibel meter

The people who get hurt by noise - workshop staff, shop-floor workers, people running a single machine in a
small unit - usually have a phone and no meter. A phone mic cannot give a legal-grade SPL reading: its
sensitivity varies by model and by how it is held. So the app is built to be honest about exactly that:

- it reports a **level with an uncertainty band**, not a single authoritative number;
- it offers a **one-point calibration** against a reference meter if the user has access to one, and shows
  how the band narrows when they do;
- the dose is reported with the band propagated, because a 3 dB level error is a doubling of dose.

## Model and measured numbers

Classifier: 6 classes (machinery, vehicles, alarms, people, nature, other) over ESC-50, the public
environmental-sound dataset (2,000 real 5-second recordings, CC BY-NC).

Features: log-mel spectrogram statistics (mean, standard deviation, 10th and 90th percentile, mean absolute
first difference and its standard deviation over 40 mel bands), plus spectral centroid, rolloff, zero-crossing
rate and log-energy statistics. 250 features per clip.

Training: a small numpy multi-layer perceptron (250-64-6) with class-balanced weights, trained from scratch.

Evaluation: **5-fold cross-validation using ESC-50's own official folds**. Every number below is out-of-fold,
on recordings the model never saw.

| Measure | Value |
|---|---|
| Mean per-fold accuracy | 65.2% |
| Pooled out-of-fold accuracy | 65.2% |
| Per-class recall: machinery | 64.0% |
| vehicles | 66.9% |
| alarms | 67.5% |
| people | 64.4% |
| nature | 63.4% |
| other | 68.8% |

What that means, stated plainly: chance is 16.7% on six classes and a majority-class guess scores about 38%,
so 65% is a real signal but it is not a solved problem. Confusion is spread fairly evenly rather than
concentrated, which is what you want from a model whose job is to hint at the source, not to certify it. The
app shows the class probabilities rather than a single label, and never uses the class to change the dose.

## Honest limits

- ESC-50 is not a workplace-noise dataset. Its recordings are short clips of everyday and environmental sound;
  a workshop has overlapping sources, machinery harmonics and reverberation that this data does not capture.
- The level estimate is uncalibrated by default. Absolute error depends on the phone model; the app reports the
  band instead of hiding it.
- No field validation. Nothing here has been compared against a calibrated sound level meter in a real
  workplace, and the app says so on screen.
- Not a compliance instrument. It does not replace a Type 1 or Type 2 meter for a legal noise assessment.

## Run it

```bash
# rebuild the dataset and the model (needs ESC-50 in ../data/ESC-50-master)
python3 src/build_dataset.py
python3 src/train.py          # writes out/metrics.json

# the app
cd web && python3 -m http.server 8811
# open http://127.0.0.1:8811
```

## Layout

```
src/labels.py         ESC-50 categories mapped to the six workplace classes
src/features.py       log-mel and spectral features
src/build_dataset.py  feature extraction over the 2,000 clips
src/train.py          5-fold CV, numpy MLP, writes out/metrics.json
web/                  the app: mic capture, A-weighting, Leq and dose, classifier in JS, report view
```

## Data and libraries

- ESC-50 (Karol Piczak, CC BY-NC 3.0) for the classifier. Not redistributed here; the loader expects a local copy.
- No pretrained models. The network is trained from scratch in numpy.
- Python standard library, numpy and scipy for training; no runtime dependencies in the browser.

## AI assistance

Built with AI assistance under the entrant's direction, disclosed here and in the entry.
