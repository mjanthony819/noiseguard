import { extract, predict } from './features.js';

const SR = 16000, FFT = 512, WIN = 2 * SR;          // 2-second analysis window
const el = id => document.getElementById(id);
const CLASS_LABEL = { machinery:'machinery', vehicles:'vehicles', alarms:'alarms',
                      people:'people', nature:'nature', other:'other' };

let model = null, ctx = null, stream = null, srcNode = null, proc = null;
let ring = new Float32Array(WIN), ringPos = 0, filled = 0;
let sessionStart = null, doseAccum = 0, lastTick = null, energySum = 0, energyN = 0;
let running = false, demoTimer = null;

// A-weighting gain per FFT bin (IEC 61672 analogue transfer function, evaluated at bin centre frequencies)
const AW = (() => {
  const g = new Float64Array(FFT/2+1);
  for (let k=0;k<g.length;k++){
    const f = k*SR/FFT;
    if (f < 1) { g[k] = 0; continue; }
    const f2 = f*f, f4 = f2*f2;
    const num = 12194*12194 * f4;
    const den = (f2 + 20.6*20.6) * Math.sqrt((f2 + 107.7*107.7)*(f2 + 737.9*737.9)) * (f2 + 12194*12194);
    const a = num/den;
    g[k] = a*a;                      // power gain
  }
  return g;
})();

function fftPower(buf){
  const re = new Float64Array(FFT), im = new Float64Array(FFT);
  for (let i=0;i<FFT;i++) re[i] = buf[i] * (0.5 - 0.5*Math.cos(2*Math.PI*i/(FFT-1)));
  // simple DFT-free FFT: reuse the radix-2 implementation from features.js by re-implementing here
  (function fft(re, im){
    const n = re.length;
    for (let i=1,j=0;i<n;i++){ let bit=n>>1; for(; j&bit; bit>>=1) j^=bit; j^=bit;
      if(i<j){ let t=re[i]; re[i]=re[j]; re[j]=t; t=im[i]; im[i]=im[j]; im[j]=t; } }
    for (let len=2; len<=n; len<<=1){
      const ang=-2*Math.PI/len, wr=Math.cos(ang), wi=Math.sin(ang);
      for (let i=0;i<n;i+=len){ let cr=1, ci=0;
        for (let k=0;k<len/2;k++){
          const ur=re[i+k], ui=im[i+k];
          const vr=re[i+k+len/2]*cr-im[i+k+len/2]*ci, vi=re[i+k+len/2]*ci+im[i+k+len/2]*cr;
          re[i+k]=ur+vr; im[i+k]=ui+vi; re[i+k+len/2]=ur-vr; im[i+k+len/2]=ui-vi;
          const ncr=cr*wr-ci*wi; ci=cr*wi+ci*wr; cr=ncr; } } }
  })(re, im);
  const p = new Float64Array(FFT/2+1);
  for (let k=0;k<p.length;k++) p[k] = re[k]*re[k] + im[k]*im[k];
  return p;
}

function aWeightedDb(buf){
  const p = fftPower(buf);
  let s = 0;
  for (let k=0;k<p.length;k++) s += p[k]*AW[k];
  const meanSquare = s / (FFT*FFT/4);          // normalise for window gain
  return 10*Math.log10(meanSquare + 1e-20);
}

function offsetDb(){ return parseFloat(el('offset').value) || 95; }

function bandFor(level){
  const cal = el('offset').dataset.calibrated === '1';
  const half = cal ? 3 : 8;                    // uncalibrated phones: ±8 dB, calibrated: ±3 dB
  return { half, lo: level-half, hi: level+half };
}

function tick(){
  if (!running) return;
  const buf = new Float32Array(FFT);
  // take the newest FFT samples from the ring buffer
  for (let i=0;i<FFT;i++) buf[i] = ring[(ringPos - FFT + i + WIN) % WIN];
  const dbfs = aWeightedDb(buf);
  const level = dbfs + offsetDb();
  const b = bandFor(level);
  el('level').textContent = level.toFixed(1);
  el('band').textContent = `likely between ${b.lo.toFixed(0)} and ${b.hi.toFixed(0)} dBA (${b.half === 8 ? 'uncalibrated' : 'calibrated'})`;
  el('meter').style.width = Math.max(0, Math.min(100, (level-40)/50*100)).toFixed(1) + '%';

  // dose: NIOSH, 85 dBA criterion, 3 dB exchange, 8-hour reference duration
  const now = performance.now();
  const dt = lastTick ? (now - lastTick)/1000 : 0;
  lastTick = now;
  const allowedHours = 8 / Math.pow(2, (level-85)/3);
  doseAccum += (dt/3600) / allowedHours * 100;
  el('dose').textContent = doseAccum.toFixed(doseAccum < 10 ? 1 : 0);
  const dHalf = b.half;
  el('doseband').textContent = `at ${b.lo.toFixed(0)}-${b.hi.toFixed(0)} dBA this session would read `
    + `${(doseAccum/Math.pow(2, dHalf/3)).toFixed(0)}-${(doseAccum*Math.pow(2, dHalf/3)).toFixed(0)}%`;

  energySum += Math.pow(10, level/10) * Math.max(dt, 0.001); energyN += Math.max(dt, 0.001);
  el('leq').textContent = `Leq ${(10*Math.log10(energySum/energyN)).toFixed(1)} dBA`;

  const secs = Math.floor((now - sessionStart)/1000);
  el('clock').textContent = `${Math.floor(secs/60)}:${String(secs%60).padStart(2,'0')}`;
}

function classify(){
  if (!model || filled < WIN) return;
  const buf = new Float32Array(WIN);
  for (let i=0;i<WIN;i++) buf[i] = ring[(ringPos + i) % WIN];
  const f = extract(buf);
  const p = predict(model, f);
  const rows = p.map((v,i)=>({cls: model.classes[i], p: v})).sort((a,b)=>b.p-a.p);
  el('classes').innerHTML = rows.map(r =>
    `<div class="cls"><span>${CLASS_LABEL[r.cls] || r.cls}</span>
     <span class="bar"><div style="width:${(r.p*100).toFixed(0)}%"></div></span>
     <span>${(r.p*100).toFixed(0)}%</span></div>`).join('');
}

function pump(samples){
  for (const s of samples){
    ring[ringPos] = s; ringPos = (ringPos+1) % WIN; filled = Math.min(WIN, filled+1);
  }
}

async function start(){
  if (running) return;
  model = model || await fetch('model.json').then(r => r.json());
  stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false, noiseSuppression:false, autoGainControl:false}});
  ctx = new AudioContext({sampleRate: SR});
  srcNode = ctx.createMediaStreamSource(stream);
  proc = ctx.createScriptProcessor(2048, 1, 1);
  proc.onaudioprocess = e => pump(e.inputBuffer.getChannelData(0));
  srcNode.connect(proc); proc.connect(ctx.destination);
  begin();
}

function begin(){
  running = true; sessionStart = performance.now(); lastTick = null;
  el('start').disabled = true; el('stop').disabled = false;
  setInterval(tick, 200); setInterval(classify, 2000);
}

function stop(){
  running = false;
  if (proc) { proc.disconnect(); proc.onaudioprocess = null; }
  if (srcNode) srcNode.disconnect();
  if (ctx) ctx.close();
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (demoTimer) clearInterval(demoTimer);
  el('start').disabled = false; el('stop').disabled = true;
}

// Demo mode: a synthesised workshop-like signal so the app can be shown without a microphone.
function demo(){
  model = model || null;
  fetch('model.json').then(r => r.json()).then(m => { model = m; });
  running = true; sessionStart = performance.now(); lastTick = null;
  el('start').disabled = true; el('stop').disabled = false;
  let t = 0;
  demoTimer = setInterval(() => {
    const block = new Float32Array(1600);
    for (let i=0;i<block.length;i++){
      const tt = (t+i)/SR;
      const hum = 0.10*Math.sin(2*Math.PI*120*tt);
      const grind = 0.05*(Math.random()*2-1)*Math.abs(Math.sin(2*Math.PI*7*tt));
      const clank = (Math.random() < 0.0006) ? 0.5*(Math.random()*2-1) : 0;
      block[i] = Math.max(-1, Math.min(1, hum + grind + clank));
    }
    t += block.length;
    pump(block);
  }, 100);
  setInterval(tick, 200); setInterval(classify, 2000);
}

el('start').addEventListener('click', start);
el('stop').addEventListener('click', stop);
el('demo').addEventListener('click', demo);
el('offset').addEventListener('input', () => { el('offset').dataset.calibrated = '0'; });
document.addEventListener('DOMContentLoaded', () => {
  fetch('model.json').then(r => r.json()).then(m => { model = m; });
});

const _q = new URLSearchParams(location.search);
if (_q.has('offset')) { const o = el('offset'); o.value = _q.get('offset'); o.dataset.calibrated = _q.has('calibrated') ? '1' : '0'; }
if (_q.has('demo')) setTimeout(demo, 400);
