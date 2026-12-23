import numpy as np
from scipy.signal import resample_poly

SR = 16000
N_FFT = 512
HOP = 160
N_MELS = 40

def _mel_fb(sr=SR, n_fft=N_FFT, n_mels=N_MELS):
    def hz2mel(f): return 2595*np.log10(1+f/700.0)
    def mel2hz(m): return 700*(10**(m/2595.0)-1)
    lo, hi = hz2mel(60), hz2mel(sr/2)
    pts = mel2hz(np.linspace(lo, hi, n_mels+2))
    bins = np.floor((n_fft+1)*pts/sr).astype(int)
    fb = np.zeros((n_mels, n_fft//2+1))
    for m in range(1, n_mels+1):
        l, c, r = bins[m-1], bins[m], bins[m+1]
        if c == l: c = l+1
        if r <= c: r = c+1
        for k in range(l, c): fb[m-1, k] = (k-l)/max(1, c-l)
        for k in range(c, r): fb[m-1, k] = (r-k)/max(1, r-c)
    return fb

FB = _mel_fb()

def load_wav(path):
    from scipy.io import wavfile
    sr, x = wavfile.read(path)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1: x = x.mean(axis=1)
    x = x/max(1e-9, np.max(np.abs(x)))
    if sr != SR: x = resample_poly(x, SR, sr)
    return x

def feats(x):
    if len(x) < N_FFT: x = np.pad(x, (0, N_FFT-len(x)))
    n = 1 + (len(x)-N_FFT)//HOP
    idx = np.arange(N_FFT)[None, :] + HOP*np.arange(n)[:, None]
    frames = x[idx]*np.hanning(N_FFT)[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1))**2
    mel = np.log(spec @ FB.T + 1e-8)            # (n, 40)
    freqs = np.fft.rfftfreq(N_FFT, 1/SR)
    mag = np.sqrt(spec)
    centroid = (mag*freqs).sum(1)/(mag.sum(1)+1e-9)
    cum = np.cumsum(mag, axis=1); tot = cum[:, -1:]+1e-9
    rolloff = freqs[np.argmax(cum/tot >= 0.85, axis=1)]
    zcr = np.array([np.mean(np.abs(np.diff(np.sign(f)))>0) for f in frames])
    e = np.log(spec.sum(1)+1e-9)
    d1 = np.diff(mel, axis=0) if len(mel) > 1 else np.zeros((1, mel.shape[1]))
    stats = [mel.mean(0), mel.std(0), np.percentile(mel, 10, axis=0), np.percentile(mel, 90, axis=0),
             np.abs(d1).mean(0), d1.std(0)]
    extra = [np.array([centroid.mean(), centroid.std(), rolloff.mean(), rolloff.std(),
                       zcr.mean(), zcr.std(), e.mean(), e.std(), mel.max(), mel.min()])]
    return np.concatenate(stats+extra).astype(np.float64)
