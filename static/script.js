/* ============================================================
   SIGNAL — ASL Recognition Lab
   Frontend for a sign-language recognition ML project.

   HOW TO WIRE UP YOUR OWN TRAINED MODEL:
   ----------------------------------------------------------
   All classification happens in classifyLandmarks(landmarks).
   It currently runs a lightweight geometric/heuristic classifier
   (finger curl + spread) that recognizes a demo subset of letters
   without needing a trained model, so the whole app is usable
   out of the box.

   To use YOUR trained model instead (TensorFlow.js, ONNX runtime
   web, or a remote inference API), replace the body of
   classifyLandmarks() so it returns an array of
   { letter, score } objects (score 0-1), sorted descending,
   e.g.:

     async function classifyLandmarks(landmarks) {
       const input = flattenLandmarks(landmarks); // 21*3 floats
       const output = await yourModel.predict(input).data();
       return labelsFromLogits(output); // -> [{letter,score}, ...]
     }

   The rest of the UI (spectrum bars, sentence builder, stats,
   history log) works unchanged as long as that contract holds.
   ============================================================ */

// ---------- state ----------
const state = {
  running: false,
  camera: null,
  hands: null,
  lastLandmarks: null,
  currentLetter: null,
  stableLetter: null,
  stableFrames: 0,
  stableNeeded: 10,
  cooldown: 0,
  threshold: 70,
  sentence: '',
  signsDecoded: 0,
  confSum: 0,
  streak: 0,
  bestStreak: 0,
  sessionStart: null,
  timerHandle: null,
  frameCount: 0,
  lastFpsTime: performance.now(),
  practiceIndex: 1,
  practiceCorrect: 0,
  practiceTotal: 0,
  lastPinchTime: 0,
  lastOpenPalmTime: 0,
};

// Demo-supported letters (heuristic classifier). Extend this once
// you plug in a trained model that covers the full alphabet.
const SUPPORTED = ['A','B','D','I','L','U','V','W','Y'];

const ALPHABET_INFO = {
  A:"Make a fist with the thumb resting alongside the fingers.",
  B:"Hold four fingers straight up together, thumb folded across the palm.",
  C:"Curve the whole hand into a 'C' shape, as if holding a cup.",
  D:"Index finger points up, other fingers curl to touch the thumb.",
  E:"Curl all fingertips down to touch the thumb, hand closed.",
  F:"Touch thumb and index tip together, other three fingers up.",
  G:"Point index finger and thumb sideways, like a small gun shape.",
  H:"Index and middle finger extended together, pointing sideways.",
  I:"Only the pinky finger stands up, rest of the hand closed.",
  J:"Like 'I', then trace a small J in the air with the pinky.",
  K:"Index and middle finger up in a V, thumb between them.",
  L:"Thumb and index finger extended at a right angle, forming an L.",
  M:"Thumb tucked under three fingers folded over it.",
  N:"Thumb tucked under two fingers folded over it.",
  O:"Fingertips and thumb curve together forming an 'O'.",
  P:"Like K, but pointed downward.",
  Q:"Like G, but pointed downward.",
  R:"Index and middle finger crossed.",
  S:"A closed fist with the thumb wrapped across the front.",
  T:"Thumb tucked between index and middle finger, fist closed.",
  U:"Index and middle finger extended together, pointing up.",
  V:"Index and middle finger extended and spread apart.",
  W:"Index, middle and ring finger extended and spread.",
  X:"Index finger curled into a hook shape.",
  Y:"Thumb and pinky extended outward, middle fingers folded down.",
  Z:"Index finger traces the letter Z in the air."
};

// ---------- DOM refs ----------
const $ = (id) => document.getElementById(id);
const video = $('video');
const overlay = $('overlay');
const octx = overlay.getContext('2d');
const camStage = $('camStage');
const camEmpty = $('camEmpty');
const startBtn = $('startBtn');
const stopBtn = $('stopBtn');
const statusDot = $('statusDot');
const statusText = $('statusText');
const handState = $('handState');
const bigLetter = $('bigLetter');
const confReadout = $('confReadout');
const spectrumEl = $('spectrum');
const sentenceBox = $('sentenceBox');
const sentenceText = $('sentenceText');
const fpsTag = $('fpsTag');
const toast = $('toast');
const thresholdSlider = $('thresholdSlider');
const thresholdVal = $('thresholdVal');

// ---------- utility ----------
function showToast(msg){
  toast.textContent = msg;
  toast.classList.add('show');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(()=> toast.classList.remove('show'), 2200);
}

function fmtTime(sec){
  const m = String(Math.floor(sec/60)).padStart(2,'0');
  const s = String(Math.floor(sec%60)).padStart(2,'0');
  return `${m}:${s}`;
}

// ---------- geometric heuristic classifier ----------
// landmarks: array of 21 {x,y,z} normalized points from MediaPipe Hands
function dist(a,b){ return Math.hypot(a.x-b.x, a.y-b.y); }

function fingerExtended(tip, pip, mcp){
  // "extended" if tip is meaningfully further from mcp than pip is,
  // along the finger's own direction (robust-ish to hand tilt).
  const dTip = dist(tip, mcp);
  const dPip = dist(pip, mcp);
  return dTip > dPip * 1.18;
}

function thumbExtended(tip, ip, mcp, wrist){
  // thumb extended sideways away from the palm
  const spread = dist(tip, wrist);
  const base = dist(mcp, wrist);
  return spread > base * 1.35;
}

function getFingerState(lm){
  const thumb = thumbExtended(lm[4], lm[3], lm[2], lm[0]);
  const index = fingerExtended(lm[8], lm[6], lm[5]);
  const middle = fingerExtended(lm[12], lm[10], lm[9]);
  const ring = fingerExtended(lm[16], lm[14], lm[13]);
  const pinky = fingerExtended(lm[20], lm[18], lm[17]);
  return {thumb, index, middle, ring, pinky};
}

// Reference patterns for the demo letter subset.
// score = fraction of fingers matching expected extended/curled state,
// with a couple of extra geometric tie-breakers (spread) for V vs U / W.
function classifyLandmarks(lm){
  const f = getFingerState(lm);
  const spreadIndexMiddle = dist(lm[8], lm[12]);
  const spreadMiddleRing = dist(lm[12], lm[16]);
  const palmWidth = dist(lm[5], lm[17]) || 0.001;
  const wideVW = (spreadIndexMiddle / palmWidth) > 0.42;

  const patterns = {
    A: {thumb:false,index:false,middle:false,ring:false,pinky:false},
    B: {thumb:false,index:true, middle:true, ring:true, pinky:true },
    D: {thumb:false,index:true, middle:false,ring:false,pinky:false},
    I: {thumb:false,index:false,middle:false,ring:false,pinky:true },
    L: {thumb:true, index:true, middle:false,ring:false,pinky:false},
    U: {thumb:false,index:true, middle:true, ring:false,pinky:false},
    V: {thumb:false,index:true, middle:true, ring:false,pinky:false},
    W: {thumb:false,index:true, middle:true, ring:true, pinky:false},
    Y: {thumb:true, index:false,middle:false,ring:false,pinky:true },
  };

  const keys = ['thumb','index','middle','ring','pinky'];
  const results = [];
  for(const letter of SUPPORTED){
    const p = patterns[letter];
    let matches = 0;
    for(const k of keys){ if(f[k] === p[k]) matches++; }
    let score = matches / keys.length;

    // tie-breakers for visually similar shapes
    if(letter === 'V' && f.index && f.middle && !f.ring){ score = wideVW ? score + 0.12 : score - 0.12; }
    if(letter === 'U' && f.index && f.middle && !f.ring){ score = !wideVW ? score + 0.12 : score - 0.12; }

    results.push({ letter, score: Math.max(0, Math.min(1, score)) });
  }

  results.sort((a,b)=> b.score - a.score);
  return results;
}

// gesture shortcuts: open palm = space, pinch (thumb+index close, rest curled) = delete
function isOpenPalm(f){ return f.thumb && f.index && f.middle && f.ring && f.pinky; }
function isPinchDelete(lm, f){
  const pinchDist = dist(lm[4], lm[8]);
  return pinchDist < 0.05 && !f.middle && !f.ring && !f.pinky;
}

// ---------- drawing ----------
const HAND_CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],
  [0,9],[9,10],[10,11],[11,12],[0,13],[13,14],[14,15],[15,16],
  [0,17],[17,18],[18,19],[19,20],[5,9],[9,13],[13,17]];

function drawLandmarks(lm){
  octx.clearRect(0,0,overlay.width, overlay.height);
  const w = overlay.width, h = overlay.height;
  octx.lineWidth = 2.5;
  octx.strokeStyle = 'rgba(143,227,196,0.85)';
  octx.beginPath();
  for(const [a,b] of HAND_CONNECTIONS){
    octx.moveTo(lm[a].x*w, lm[a].y*h);
    octx.lineTo(lm[b].x*w, lm[b].y*h);
  }
  octx.stroke();
  for(let i=0;i<lm.length;i++){
    const p = lm[i];
    octx.beginPath();
    octx.arc(p.x*w, p.y*h, i===0?5:3.5, 0, Math.PI*2);
    octx.fillStyle = i===4||i===8||i===12||i===16||i===20 ? '#F2A93B' : '#8FE3C4';
    octx.fill();
  }
}

// ---------- UI updates ----------
function renderSpectrum(results){
  const top = results.slice(0,5);
  spectrumEl.innerHTML = top.map(r => `
    <div class="spec-row">
      <div class="spec-letter">${r.letter}</div>
      <div class="spec-track"><div class="spec-fill" style="width:${(r.score*100).toFixed(0)}%"></div></div>
      <div class="spec-pct">${(r.score*100).toFixed(0)}%</div>
    </div>
  `).join('');
}

function updateBigLetter(letter, score, hit){
  if(letter){
    bigLetter.textContent = letter;
    bigLetter.classList.remove('idle');
    confReadout.innerHTML = `${(score*100).toFixed(0)}<span>% confidence</span>`;
  } else {
    bigLetter.innerHTML = '···<div class="ring"></div>';
    bigLetter.classList.add('idle');
    confReadout.innerHTML = `0<span>% confidence</span>`;
  }
  bigLetter.classList.toggle('hit', !!hit);
}

function appendToSentence(ch){
  state.sentence += ch;
  sentenceText.textContent = state.sentence;
  sentenceBox.classList.toggle('empty', state.sentence.length === 0);
}

function pushLog(letter, score){
  const list = $('logList');
  if(list.querySelector('.log-empty')) list.innerHTML = '';
  const row = document.createElement('div');
  row.className = 'log-row';
  const t = new Date();
  row.innerHTML = `
    <div class="t">${t.toLocaleTimeString([], {hour12:false})}</div>
    <div class="l">${letter}</div>
    <div class="bar-mini"><i style="width:${(score*100).toFixed(0)}%"></i></div>
    <div class="t">${(score*100).toFixed(0)}%</div>
  `;
  list.prepend(row);
  while(list.children.length > 40) list.removeChild(list.lastChild);
}

function updateStats(){
  $('statSigns').textContent = state.signsDecoded;
  $('statAcc').textContent = state.signsDecoded ? Math.round((state.confSum/state.signsDecoded)*100)+'%' : '0%';
  $('statStreak').textContent = state.streak;
}

function tickTimer(){
  if(!state.sessionStart) return;
  const sec = (Date.now() - state.sessionStart)/1000;
  $('statTime').textContent = fmtTime(sec);
}

// ---------- practice mode ----------
const PRACTICE_LETTERS = SUPPORTED;
function setPracticeTarget(){
  const letter = PRACTICE_LETTERS[state.practiceIndex % PRACTICE_LETTERS.length];
  $('practiceTarget').textContent = letter;
  $('practiceTxt').textContent = letter;
}
$('practiceNext').addEventListener('click', ()=>{
  state.practiceIndex++;
  setPracticeTarget();
});
setPracticeTarget();

function checkPractice(letter, score){
  if(!document.getElementById('tab-practice').classList.contains('active')) return;
  const target = $('practiceTarget').textContent;
  if(letter === target && score >= state.threshold/100){
    state.practiceCorrect++;
    state.practiceTotal++;
    $('practiceScore').textContent = `${state.practiceCorrect} / ${state.practiceTotal}`;
    showToast(`✓ Matched "${letter}" — nice signing!`);
    state.practiceIndex++;
    setPracticeTarget();
  }
}

// ---------- main recognition loop callback ----------
function onResults(results){
  state.frameCount++;
  const now = performance.now();
  if(now - state.lastFpsTime > 1000){
    fpsTag.textContent = `${state.frameCount} fps`;
    state.frameCount = 0;
    state.lastFpsTime = now;
  }

  overlay.width = video.videoWidth || 640;
  overlay.height = video.videoHeight || 480;

  if(!results.multiHandLandmarks || results.multiHandLandmarks.length === 0){
    octx.clearRect(0,0,overlay.width, overlay.height);
    handState.textContent = 'No hand detected';
    updateBigLetter(null, 0, false);
    spectrumEl.innerHTML = '';
    state.stableLetter = null;
    state.stableFrames = 0;
    return;
  }

  handState.textContent = 'Hand tracked';
  const lm = results.multiHandLandmarks[0];
  drawLandmarks(lm);

  const f = getFingerState(lm);
  const scored = classifyLandmarks(lm);
  renderSpectrum(scored);

  const top = scored[0];
  const thresholdFrac = state.threshold/100;
  const hit = top.score >= thresholdFrac;
  updateBigLetter(top.letter, top.score, hit);

  // stability + cooldown gating before committing a letter
  if(hit && top.letter === state.stableLetter){
    state.stableFrames++;
  } else {
    state.stableLetter = top.letter;
    state.stableFrames = hit ? 1 : 0;
  }

  if(state.cooldown > 0) state.cooldown--;

  // gesture shortcuts
  if(isOpenPalm(f) && now - state.lastOpenPalmTime > 1200){
    state.lastOpenPalmTime = now;
    appendToSentence(' ');
    showToast('␣ Space added');
  } else if(isPinchDelete(lm, f) && now - state.lastPinchTime > 900){
    state.lastPinchTime = now;
    state.sentence = state.sentence.slice(0,-1);
    sentenceText.textContent = state.sentence;
    sentenceBox.classList.toggle('empty', state.sentence.length===0);
    showToast('⌫ Deleted last character');
  } else if(hit && state.stableFrames === state.stableNeeded && state.cooldown === 0){
    commitLetter(top.letter, top.score);
    state.cooldown = 22;
  }
}

function commitLetter(letter, score){
  appendToSentence(letter);
  pushLog(letter, score);
  state.signsDecoded++;
  state.confSum += score;
  state.streak++;
  updateStats();
  checkPractice(letter, score);
}

// ---------- camera lifecycle ----------
async function startCamera(){
  startBtn.disabled = true;
  startBtn.textContent = 'Starting…';
  statusText.textContent = 'Loading model…';
  statusDot.className = 'dot warn';

  try{
    state.hands = new Hands({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
    });
    state.hands.setOptions({
      maxNumHands: 1,
      modelComplexity: 1,
      minDetectionConfidence: 0.7,
      minTrackingConfidence: 0.6
    });
    state.hands.onResults(onResults);

    state.camera = new Camera(video, {
      onFrame: async () => { await state.hands.send({image: video}); },
      width: 640,
      height: 480
    });
    await state.camera.start();

    camEmpty.style.display = 'none';
    camStage.classList.add('active');
    statusDot.className = 'dot live';
    statusText.textContent = 'Model live';
    state.running = true;
    state.sessionStart = Date.now();
    state.timerHandle = setInterval(tickTimer, 500);
    showToast('Camera started — sign into frame to begin.');
  } catch(err){
    console.error(err);
    statusText.textContent = 'Camera error';
    statusDot.className = 'dot';
    showToast('Could not access camera. Check browser permissions.');
    startBtn.disabled = false;
    startBtn.textContent = 'Start Camera';
  }
}

function stopCamera(){
  if(state.camera){ state.camera.stop(); }
  state.running = false;
  statusDot.className = 'dot warn';
  statusText.textContent = 'Paused';
  clearInterval(state.timerHandle);
  camStage.classList.remove('active');
}

// ---------- event wiring ----------
startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', ()=>{
  if(state.running){ stopCamera(); stopBtn.textContent = '▶ Resume'; }
  else { startCamera(); stopBtn.textContent = '⏸ Pause'; }
});

$('spaceBtn').addEventListener('click', ()=> appendToSentence(' '));
$('backspaceBtn').addEventListener('click', ()=>{
  state.sentence = state.sentence.slice(0,-1);
  sentenceText.textContent = state.sentence;
  sentenceBox.classList.toggle('empty', state.sentence.length===0);
});
$('clearBtn').addEventListener('click', ()=>{
  state.sentence = '';
  sentenceText.textContent = '';
  sentenceBox.classList.add('empty');
});
$('speakBtn').addEventListener('click', ()=>{
  if(!state.sentence.trim()){ showToast('Nothing to speak yet.'); return; }
  const utter = new SpeechSynthesisUtterance(state.sentence);
  speechSynthesis.speak(utter);
});

$('resetStatsBtn').addEventListener('click', ()=>{
  state.signsDecoded = 0; state.confSum = 0; state.streak = 0;
  state.sessionStart = Date.now();
  updateStats();
  $('logList').innerHTML = '<div class="log-empty">No signs recognized yet — start the camera and sign into frame.</div>';
  showToast('Session reset.');
});

thresholdSlider.addEventListener('input', (e)=>{
  state.threshold = parseInt(e.target.value,10);
  thresholdVal.textContent = state.threshold + '%';
});

$('themeToggle').addEventListener('click', ()=>{
  const html = document.documentElement;
  const isLight = html.getAttribute('data-theme') === 'light';
  html.setAttribute('data-theme', isLight ? 'dark' : 'light');
});

document.querySelectorAll('.tab').forEach(tab=>{
  tab.addEventListener('click', ()=>{
    document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
    document.querySelectorAll('.section').forEach(s=>s.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('tab-'+tab.dataset.tab).classList.add('active');
  });
});

// ---------- build alphabet reference grid ----------
function letterGlyphSVG(letter, supported){
  // small abstract "signal waveform" glyph per letter — decorative, on-brand
  const seed = letter.charCodeAt(0);
  const bars = Array.from({length:14}, (_,i)=>{
    const h = 4 + ((seed*(i+3)) % 22);
    return h;
  });
  const color = supported ? 'var(--mint)' : 'var(--text-faint)';
  const rects = bars.map((h,i)=>`<rect x="${i*10+2}" y="${34-h}" width="5" height="${h}" rx="1.5" fill="${color}" opacity="${supported?0.9:0.5}"/>`).join('');
  return `<svg viewBox="0 0 140 34" preserveAspectRatio="none">${rects}</svg>`;
}

const alphaGrid = $('alphaGrid');
alphaGrid.innerHTML = Object.keys(ALPHABET_INFO).map(letter=>{
  const supported = SUPPORTED.includes(letter);
  return `
    <div class="alpha-card ${supported?'supported':''}">
      <div class="glyph">${letterGlyphSVG(letter, supported)}</div>
      <div class="top-row">
        <div class="letter">${letter}</div>
        <div class="badge">${supported ? 'Live demo' : 'Needs model'}</div>
      </div>
      <div class="desc">${ALPHABET_INFO[letter]}</div>
    </div>
  `;
}).join('');

// initial UI state
updateStats();
thresholdVal.textContent = state.threshold + '%';