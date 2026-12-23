// JS port of src/features.py. Same constants, same maths, so the browser model sees what Python trained on.
const SR = 16000, N_FFT = 512, HOP = 160, N_MELS = 40;

function hz2mel(f){ return 2595*Math.log10(1+f/700); }
function mel2hz(m){ return 700*(Math.pow(10, m/2595)-1); }

const FB = (() => {
  const lo = hz2mel(60), hi = hz2mel(SR/2), n = N_MELS+2;
  const pts = [], bins = [];
  for (let i=0;i<n;i++) pts.push(mel2hz(lo + (hi-lo)*i/(n-1)));
  for (const p of pts) bins.push(Math.floor((N_FFT+1)*p/SR));
  const fb = [];
  for (let m=1;m<=N_MELS;m++){
    let l = bins[m-1], c = bins[m], r = bins[m+1];
    if (c === l) c = l+1;
    if (r <= c) r = c+1;
    const row = new Float64Array(N_FFT/2+1);
    for (let k=l;k<c;k++) row[k] = (k-l)/Math.max(1, c-l);
    for (let k=c;k<r;k++) row[k] = (r-k)/Math.max(1, r-c);
    fb.push(row);
  }
  return fb;
})();

function hann(n){ const w = new Float64Array(n); for (let i=0;i<n;i++) w[i] = 0.5-0.5*Math.cos(2*Math.PI*i/(n-1)); return w; }
const HANN = hann(N_FFT);

// in-place iterative radix-2 FFT
function fft(re, im){
  const n = re.length;
  for (let i=1,j=0;i<n;i++){
    let bit = n>>1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j){ let t=re[i]; re[i]=re[j]; re[j]=t; t=im[i]; im[i]=im[j]; im[j]=t; }
  }
  for (let len=2; len<=n; len<<=1){
    const ang = -2*Math.PI/len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i=0;i<n;i+=len){
      let cr = 1, ci = 0;
      for (let k=0;k<len/2;k++){
        const ur = re[i+k], ui = im[i+k];
        const vr = re[i+k+len/2]*cr - im[i+k+len/2]*ci;
        const vi = re[i+k+len/2]*ci + im[i+k+len/2]*cr;
        re[i+k] = ur+vr; im[i+k] = ui+vi;
        re[i+k+len/2] = ur-vr; im[i+k+len/2] = ui-vi;
        const ncr = cr*wr - ci*wi; ci = cr*wi + ci*wr; cr = ncr;
      }
    }
  }
}

function percentile(sorted, p){
  const idx = (sorted.length-1)*p, lo = Math.floor(idx), hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi]-sorted[lo])*(idx-lo);
}

function extract(x){                       // x: Float32Array/Float64Array at 16 kHz
  const n = 1 + Math.floor((x.length-N_FFT)/HOP);
  const mel = [], centroid = [], rolloff = [], zcr = [], energy = [];
  const freqs = new Float64Array(N_FFT/2+1);
  for (let i=0;i<freqs.length;i++) freqs[i] = i*SR/N_FFT;
  for (let f=0; f<n; f++){
    const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
    for (let i=0;i<N_FFT;i++) re[i] = x[f*HOP+i]*HANN[i];
    fft(re, im);
    const mag = new Float64Array(N_FFT/2+1), power = new Float64Array(N_FFT/2+1);
    for (let k=0;k<mag.length;k++){ mag[k] = Math.hypot(re[k], im[k]); power[k] = mag[k]*mag[k]; }
    const mrow = new Float64Array(N_MELS);
    for (let m=0;m<N_MELS;m++){
      let s = 0; const row = FB[m];
      for (let k=0;k<power.length;k++) s += row[k]*power[k];
      mrow[m] = Math.log(s + 1e-8);
    }
    mel.push(mrow);
    let sm = 0, sc = 0;
    for (let k=0;k<mag.length;k++){ sm += mag[k]; sc += mag[k]*freqs[k]; }
    centroid.push(sc/(sm+1e-9));
    let cum = 0, ro = 0; const tot = sm+1e-9;
    for (let k=0;k<mag.length;k++){ cum += mag[k]; if (cum/tot >= 0.85){ ro = freqs[k]; break; } }
    rolloff.push(ro);
    let z = 0;
    for (let i=1;i<N_FFT;i++) if (Math.sign(x[f*HOP+i]) !== Math.sign(x[f*HOP+i-1])) z++;
    zcr.push(z/N_FFT);
    let e = 0; for (let k=0;k<power.length;k++) e += power[k];
    energy.push(Math.log(e+1e-9));
  }
  const out = [];
  const stats = (arr) => {
    const mean = arr.reduce((a,b)=>a+b,0)/arr.length;
    const sd = Math.sqrt(arr.reduce((a,b)=>a+(b-mean)*(b-mean),0)/arr.length);
    const s = Array.from(arr).sort((a,b)=>a-b);
    return [mean, sd, percentile(s, 0.10), percentile(s, 0.90)];
  };
  // Same ordering as src/features.py: per-band vectors first, then the spectral extras.
  const cols = [], dabs = [], dstd = [];
  for (let m=0;m<N_MELS;m++){
    const col = mel.map(r => r[m]);
    const st = stats(col);
    cols.push(st);
    const d = [];
    for (let i=1;i<col.length;i++) d.push(col[i]-col[i-1]);
    const absd = d.map(Math.abs);
    const dm = absd.reduce((a,b)=>a+b,0)/Math.max(1,absd.length);
    dabs.push(dm);
    dstd.push(Math.sqrt(absd.reduce((a,b)=>a+(b-dm)*(b-dm),0)/Math.max(1,absd.length)));
  }
  for (let j=0;j<4;j++) for (let m=0;m<N_MELS;m++) out.push(cols[m][j]);
  out.push(...dabs, ...dstd);
  const cstats = stats(centroid), rstats = stats(rolloff), zstats = stats(zcr), estats = stats(energy);
  out.push(cstats[0], cstats[1], rstats[0], rstats[1], zstats[0], zstats[1], estats[0], estats[1]);
  let mx = -Infinity, mn = Infinity;
  for (const row of mel) for (const v of row){ if (v>mx) mx=v; if (v<mn) mn=v; }
  out.push(mx, mn);
  return out;
}

function predict(model, feats){
  const xs = feats.map((v,i) => (v - model.mean[i])/model.scale[i]);
  const h = new Array(model.b1.length).fill(0);
  for (let j=0;j<h.length;j++){
    let s = model.b1[j];
    for (let i=0;i<xs.length;i++) s += xs[i]*model.W1[i][j];
    h[j] = Math.max(0, s);
  }
  const z = model.b2.slice();
  for (let k=0;k<z.length;k++) for (let j=0;j<h.length;j++) z[k] += h[j]*model.W2[j][k];
  const mx = Math.max(...z), ex = z.map(v => Math.exp(v-mx)), sum = ex.reduce((a,b)=>a+b,0);
  return ex.map(v => v/sum);
}

export { extract, predict, SR, N_FFT, HOP, N_MELS };
