# Devpost submission copy - NoiseGuard (ForgeHacks December 2026)

**Name:** NoiseGuard
**Tagline:** A noise exposure meter that also tells you what is making the noise.
**Built with:** Python, numpy, scipy, JavaScript, HTML, CSS (no frameworks, no build step)
**Links:** repo (pending GitHub access), live app (single self-contained page), demo video

## Inspiration
Hearing loss is one of the most common occupational injuries and one of the least measured. A workshop with
four machines and no meter is normal; a phone in every pocket is normal too. The gap is not a sensor, it is
trust: a phone microphone can measure *something*, but without calibration nobody can say how close that
something is to the real level, so the number gets ignored.

## What it does
NoiseGuard reads the microphone on the device and reports the exposure that actually matters:
- the A-weighted sound level, with an uncertainty band rather than a false-precision single number;
- the running Leq for the session;
- the 8-hour noise dose against NIOSH's 85 dBA criterion with a 3 dB exchange rate, with the band carried
  through, because 3 dB is a doubling of dose;
- and, from the same audio, a trained classifier that names what is driving the level: machinery, vehicles,
  alarms, people, nature or other.

Nothing is uploaded. There is no server, no account and no audio leaving the page.

## How we built it
- **Classifier:** six classes mapped from ESC-50, a public dataset of 2,000 real environmental recordings.
  Features are log-mel spectrogram statistics (mean, standard deviation, 10th and 90th percentile, mean
  absolute first difference and its standard deviation over 40 bands) plus spectral centroid, rolloff,
  zero-crossing and log-energy statistics, 250 in total.
- **Model:** a multi-layer perceptron (250-64-6) written from scratch in numpy with class-balanced weights.
- **Evaluation:** 5-fold cross-validation on ESC-50's own official folds. 65.2% out-of-fold accuracy; per-class
  recall between 63.4% and 68.8%. Chance is 16.7% and a majority-class guess is about 38%.
- **The meter:** per-bin A-weighting using the IEC 61672 analogue transfer function, applied to the same FFT
  the features use. The browser model is a direct port of the Python one, checked feature by feature against
  it (mel features agree to 0.04).
- **Honesty as a design decision:** uncalibrated phones get a ±8 dB band, a one-point calibration against a
  reference meter narrows it to ±3 dB, and the app says on screen that it is not a compliance instrument.

## Challenges
The hard part was not the model, it was refusing to pretend. A decibel app that prints "91.2 dBA" looks more
useful than one that prints "91 dBA, give or take 8", and it is less honest. Making the uncertainty visible -
in the level, in the dose, and in the per-class probabilities - is the whole product.

The second was making the browser match the training pipeline exactly. The same features have to be computed
from live microphone audio at 16 kHz in JavaScript as from the WAV files in Python, or the model is being fed
something it never saw. That check is in the repository.

## What we learned
That a 65% six-class classifier is genuinely useful when its job is to say "this is machinery, not people",
and genuinely not useful if you let it pretend to be a certified measurement. The app is built around that line.

## What's next
- A field check against a calibrated sound level meter, and reporting the offset distribution by phone model.
- Workshop recordings instead of general environmental audio, which is the dataset this really needs.
- A shift report a worker can show an employer: dose over a day, split by source.

## Built with
Python, numpy, scipy, JavaScript, HTML, CSS. Dataset: ESC-50 (CC BY-NC 3.0), not redistributed.

## AI disclosure
Built with AI assistance under the entrant's direction. Every number in this submission is produced by the
code in the repository, and the limits are stated rather than hidden.
