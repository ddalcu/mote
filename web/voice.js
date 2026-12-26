import { fileEntry } from './runtime.js';
import { android, loadLfm, cachedFiles, browserFiles } from './lfm.js';

const $ = id => document.getElementById(id);
const input = $('input'), mic = $('mic'), stop = $('stop'), status = $('status');
const log = $('messages'), main = document.querySelector('main');
const micIcon = mic.innerHTML, levels = $('levels');
const menu = $('downloadMenu'), quant = $('quant'), download = $('download');
let activeType;
let model, recording, pending, output, playAt = 0;
const sources = new Set();

const ctx = $('wave').getContext('2d');
function wave(time) {
  if ($('intro').hidden) return;
  const t = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : time/1400;
  ctx.clearRect(0,0,800,348);
  const color = ctx.createLinearGradient(0,0,800,0);
  color.addColorStop(0,'#b2daba');
  color.addColorStop(.38,'#0a9773');
  color.addColorStop(.62,'#086550');
  color.addColorStop(1,'#b9d996');
  ctx.strokeStyle = color;
  ctx.lineWidth = 7;
  ctx.lineCap = 'round';
  for (let i = -31; i <= 31; i++) {
    const x = i/31, v = Math.cos(x*Math.PI/2);
    const h = recording
      ? 2 + v*140*recording.bars.at(-1-Math.abs(i))
      : 2 + v*v*(45 + 30*Math.cos(x*11+t) + 18*Math.sin(x*20-2*t) + 7*Math.cos(x*39+t));
    ctx.beginPath();
    ctx.moveTo(400+i*12,174-h);
    ctx.lineTo(400+i*12,174+h);
    ctx.stroke();
  }
  requestAnimationFrame(wave);
}
requestAnimationFrame(wave);

function update() {
  const playing = sources.size > 0;
  const live = !!recording;
  menu.hidden = $('hint').hidden = !model || live || !!pending;
  input.disabled = !model || live || !!pending;
  input.hidden = live;
  levels.hidden = !live;
  mic.disabled = !model || (!live && !!pending);
  mic.classList.toggle('recording', live);
  mic.setAttribute('aria-label', live ? 'End call' : 'Start voice call');
  mic.title = mic.getAttribute('aria-label');
  mic.innerHTML = live ? '<svg viewBox="0 0 24 24"><path fill="currentColor" stroke="none" d="M2 11q10-8 20 0 2 2 0 4l-2 2-5-3v-3q-3-1-6 0v3l-5 3-2-2q-2-2 0-4"/></svg>' : micIcon;
  $('new').disabled = !model || live;
  $('send').hidden = !input.value.trim() || live;
  $('send').disabled = input.disabled;
  stop.hidden = !recording?.turn && !pending && !playing;
  stop.textContent = recording?.turn ? 'Send now' : live ? 'Stop reply' : 'Stop';
  $('help').textContent = live ? 'Speak to interrupt. Tap the red phone to end the call.'
    : 'Tap the mic once for a hands-free conversation.';
  for (const button of log.querySelectorAll('button')) button.disabled = live || !!pending;
  status.textContent = recording?.starting ? 'Waiting for microphone…' :
    recording?.turn ? 'Listening…' : playing ? (live ? 'LFM speaking' : 'Playing audio') :
    pending ? 'Thinking…' : live ? 'Listening…' : '';
}
function showError(err) {
  status.className = 'error';
  status.textContent = err.message || String(err);
}

async function chooseModel() {
  const type = quant.value;
  const loaded = type === activeType;
  menu.hidden = $('hint').hidden = false;
  $('select').hidden = !!model;
  menu.classList.toggle('loaded', loaded);
  download.disabled = loaded;
  const label = quant.selectedOptions[0].textContent;
  download.textContent = loaded ? type+' · Loaded' : 'Download '+label;
  const warning = type === 'IQ1_S' ? 'Experimental. Speech may be missing or unclear.'
    : type === 'IQ2_M' ? 'Experimental. Answers may be less accurate.' : '';
  $('hint').textContent = loaded ? warning : (type === 'Q4_0'
    ? 'Download from Hugging Face'+(model ? '.' : ' or choose local files.')
    : 'Community model by NANI-Nithin on Hugging Face. '+warning);
  if (!loaded && await browserFiles(type).catch(() => null) && type === quant.value) {
    download.textContent = 'Load '+label;
    $('hint').textContent = warning;
  }
}
quant.onchange = chooseModel;

async function load(files) {
  const selected = !files;
  const type = selected ? quant.value : files[0].name.match(/-(Q4_0|IQ2_M|IQ1_S)\.gguf$/)?.[1];
  if (model) {
    model.close();
    model = activeType = null;
    update();
    $('device').textContent = 'WebGPU';
    $('device').classList.remove('ready');
  }
  menu.hidden = $('select').hidden = true;
  $('hint').textContent = '';
  status.className = '';
  try {
    if (!files) {
      status.textContent = 'Opening model…';
      let last = -1;
      files = await browserFiles(type, fraction => {
        const percent = Math.floor(fraction*100);
        if (percent !== last) status.textContent = 'Downloading model · ' + percent + '%';
        last = percent;
      });
    }
    status.textContent = 'Loading model…';
    model = await loadLfm(files, fraction => {
      status.textContent = 'Loading model · ' + Math.round(fraction*100) + '%';
    });
    $('device').textContent = 'Local WebGPU';
    $('device').classList.add('ready');
    if (type) quant.value = type;
    activeType = type;
    if (selected) {
      try { localStorage.setItem('mote.lfm', type); } catch {}
    }
    chooseModel();
    update();
  } catch (e) {
    chooseModel();
    showError(e);
  }
}

download.onclick = () => load();
$('select').onclick = () => $('files').click();
$('files').onchange = () => {
  const files = Array.from($('files').files);
  $('files').value = '';
  const projector = files.find(f => /^mmproj-/i.test(f.name));
  if (files.length !== 2 || !projector) return showError(new Error('Select the model and its mmproj file together.'));
  load([files.find(f => f !== projector), projector].map(fileEntry));
};

function silence() {
  for (const src of sources) src.stop();
  sources.clear();
  playAt = 0;
}
function unlock() {
  output ??= new AudioContext();
  return output.resume();
}
function play(pcm, rate) {
  const b = output.createBuffer(1, pcm.length, rate);
  b.copyToChannel(pcm, 0);
  const src = output.createBufferSource();
  src.buffer = b;
  src.connect(output.destination);
  src.finished = new Promise(resolve => {
    src.onended = () => {
      if (sources.delete(src) && !sources.size) update();
      resolve();
    };
  });
  playAt = Math.max(playAt,output.currentTime+.025);
  src.start(playAt);
  const start = playAt;
  playAt += b.duration;
  sources.add(src);
  if (sources.size === 1) update();
  return start;
}
function replay(parent, chunks, rate, label) {
  const button = document.createElement('button');
  button.innerHTML = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>';
  button.append(label);
  button.onclick = async () => {
    await unlock();
    silence();
    for (const chunk of chunks) play(chunk,rate);
  };
  parent.append(button);
}

function message(role) {
  const el = document.createElement('article');
  el.className = role;
  log.append(el);
  return el;
}
// Stop the speakers synchronously. The next input waits for the outstanding
// GPU readback and the rewind to the last audible 80 ms frame.
async function cancel() {
  const task = pending;
  if (task && !task.signal.aborted) {
    task.stoppedAt = output.currentTime;
    task.abort();
  }
  silence();
  await task?.done;
  update();
}

function send(input) {
  const task = pending = new AbortController();
  status.className = '';
  if (typeof input === 'string') {
    silence();
    $('intro').hidden = true;
    message('user').textContent = input;
  }
  update();
  task.done = respond(input, task);
}

async function respond(input, task) {
  const { signal } = task;
  const chunks = [];
  let failure;
  const text = document.createElement('span');
  let reply;
  function show() {
    if (reply) return;
    reply = message('assistant');
    const name = document.createElement('b');
    name.textContent = 'LFM';
    reply.append(name,text);
    main.scrollTop = main.scrollHeight;
  }
  try {
    const { truncated } = await model.reply(input, {
      signal,
      onText(piece) {
        if (signal.aborted) return;
        show();
        const follow = main.scrollHeight-main.scrollTop-main.clientHeight < 60;
        text.textContent += piece;
        if (follow) main.scrollTop = main.scrollHeight;
      },
      onAudio(pcm) {
        if (signal.aborted) return;
        show();
        const chunk = { pcm, start: play(pcm,24000) };
        chunks.push(chunk);
        if (recording) {
          recording.reference.push(chunk);
          if (recording.reference.length > 5) recording.reference.shift();
          // Keep some audio ahead for smooth playback, without generating
          // the rest of a long response while its first words are playing.
          if (sources.size >= 3) return sources.values().next().value.finished;
        }
      },
    });
    if (recording) await Promise.all([...sources].map(src => src.finished));
    if (!signal.aborted) {
      show();
      if (truncated) text.textContent += ' … (reply limit reached)';
      if (!text.textContent && !chunks.length) text.textContent = 'No reply. Try again.';
    }
  } catch (e) {
    if (!signal.aborted) {
      model.reset();
      if (recording) releaseMic();
      silence();
      failure = e;
    }
  } finally {
    if (signal.aborted) {
      let heard = 0;
      for (const chunk of chunks) {
        const n = Math.max(0, Math.floor((task.stoppedAt-chunk.start)*24000));
        chunk.pcm = chunk.pcm.subarray(0,n);
        heard += chunk.pcm.length;
      }
      const chars = model.interrupt(heard);
      if (reply) {
        text.textContent = text.textContent.slice(0,chars).trimEnd();
        const note = document.createElement('small');
        note.textContent = 'Interrupted';
        reply.append(note);
      }
    }
    const audio = chunks.map(c => c.pcm).filter(c => c.length);
    if (reply && audio.length) replay(reply,audio,24000,'Replay');
    if (pending === task) pending = null;
    update();
    if (failure) showError(failure);
    main.scrollTop = main.scrollHeight;
  }
}

function duration(seconds) {
  return Math.floor(seconds/60) + ':' + String(seconds%60).padStart(2,'0');
}

// Left to right, the most recent few seconds of actual microphone levels.
// Keep the bar spacing constant when the composer changes width.
function drawLevels(bars) {
  const width = levels.clientWidth;
  const scale = window.devicePixelRatio;
  const ctx = levels.getContext('2d');
  if (levels.width !== Math.round(width*scale) || levels.height !== Math.round(46*scale)) {
    levels.width = Math.round(width*scale);
    levels.height = Math.round(46*scale);
  }
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,width,46);
  ctx.lineCap = 'round';
  ctx.lineWidth = 3;
  for (let i = bars.length-1, x = width-2; i >= 0 && x > 0; i--, x -= 6) {
    const height = bars[i]*20;
    ctx.strokeStyle = height > 1 ? '#087c5b' : '#c4d8ce';
    ctx.beginPath();
    ctx.moveTo(x,23-height);
    ctx.lineTo(x,23+height+.1);
    ctx.stroke();
  }
}

const RATE = 16000, PAUSE = .72*RATE, TAIL = .16*RATE;

// Browser echo cancellation does the main work. Also reject a delayed,
// attenuated copy of our own playback before it can trigger a new turn.
// Compare 128 points at 4 kHz, allowing up to 400 ms of speaker delay.
function echo(rec, data) {
  if (!rec.reference.length) return false;
  const now = output.currentTime;
  let micPower = 0;
  for (let i = 0; i < data.length; i += 4) micPower += data[i]*data[i];
  let match = false;
  for (const { pcm, start } of rec.reference) {
    const at = Math.floor((now-start)*24000);
    const last = Math.min(pcm.length-data.length*1.5, at);
    for (let j = Math.max(0,at-9600); j <= last; j += 3) {
      let dot = 0, power = 0;
      for (let i = 0, k = j; i < data.length; i += 4, k += 6) {
        dot += pcm[k]*data[i];
        power += pcm[k]*pcm[k];
      }
      // Learn speaker leakage from near-identical frames. Similar vowels
      // from a new speaker can correlate too, but are often much louder.
      if (dot*dot > .90*power*micPower) {
        rec.echoGainSquared = micPower/power;
        return true;
      }
      if (dot*dot > .30*power*micPower &&
          (!rec.echoGainSquared || micPower <= 4*rec.echoGainSquared*power)) match = true;
    }
  }
  return match;
}

function beginTurn(rec, db) {
  const turn = rec.turn = { chunks: rec.lead, sent: 0, peak: db };
  const stream = new ReadableStream({
    start(controller) { turn.controller = controller; },
    cancel() { turn.controller = null; },
  });
  // Retain the start of the word while confirming the speaker. Capture
  // continues into the stream even if the preceding decode is unwinding.
  rec.lead = [];
  rec.voiced = 0;
  turn.lastVoice = turn.chunks.length;
  cancel().then(() => {
    if (recording === rec) send(stream);
  });
}

function endTurn(rec) {
  const turn = rec.turn;
  rec.turn = null;
  turn.controller?.close();
  // Join once for replay, after the model consumed the original chunks.
  const block = turn.chunks[0].length;
  const pcm = new Float32Array(turn.sent*block);
  for (let i = 0; i < turn.sent; i++) pcm.set(turn.chunks[i],i*block);
  $('intro').hidden = true;
  const user = message('user');
  replay(user, [pcm], RATE, 'Voice message · ' + duration(Math.ceil(pcm.length/RATE)));
  main.scrollTop = main.scrollHeight;
  update();
}

function measure(rec, data) {
  let energy = 0;
  for (let i = 0; i < data.length; i++) energy += data[i]*data[i];
  const db = 10 * Math.log10(Math.max(1e-10, energy/data.length));
  rec.bars.copyWithin(0,1);
  rec.bars[rec.bars.length-1] = Math.min(1,Math.max(0,(db+60)/46));
  drawLevels(rec.bars);

  if (!rec.turn) {
    // Keep 320 ms of pre-roll. Idle time consumes no model context.
    rec.lead.push(data);
    if (rec.lead.length > 10) rec.lead.shift();
    if (rec.floor == null) rec.floor = Math.min(-46,Math.max(-70,db));
    const active = db > Math.max(-48,rec.floor+10);
    if (!active) rec.floor += (Math.max(-70,db)-rec.floor)*(db < rec.floor ? .2 : .03);
    rec.voiced = active && !echo(rec,data) ? rec.voiced+data.length : 0;
    if (rec.voiced < .096*RATE) return;
    beginTurn(rec,db);
  } else {
    const t = rec.turn;
    t.chunks.push(data);
    if (db > Math.max(-54,rec.floor+6,Math.min(-36,t.peak-20))) {
      t.peak = Math.max(db,t.peak-.15);
      t.lastVoice = t.chunks.length;
    }
  }

  // Hold back only the quiet tail. If speech resumes mid-pause, send
  // the intervening samples in order, without losing the next syllable.
  const t = rec.turn;
  const through = Math.min(t.chunks.length,t.lastVoice+Math.ceil(TAIL/data.length));
  while (t.controller && t.sent < through) t.controller.enqueue(t.chunks[t.sent++]);
  const message = 'Hearing you · ' + duration(Math.floor(t.chunks.length*data.length/RATE));
  if (status.textContent !== message) status.textContent = message;
  if ((t.chunks.length-t.lastVoice)*data.length >= PAUSE) endTurn(rec);
}

async function startCall() {
  silence();
  const rec = recording = { starting: true, bars: new Float32Array(112), voiced: 0, lead: [], reference: [] };
  status.className = '';
  update();
  drawLevels(rec.bars);
  try {
    await unlock();
    if (recording !== rec) return;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    if (recording !== rec) { stream.getTracks().forEach(t => t.stop()); return; }
    rec.stream = stream;
    const context = rec.context = new AudioContext({ sampleRate: RATE });
    await context.audioWorklet.addModule(new URL('./mic.js',import.meta.url));
    if (recording !== rec) return;
    const node = new AudioWorkletNode(context,'microphone');
    node.port.onmessage = ({data}) => {
      if (recording === rec) measure(rec,data);
    };
    stream.getAudioTracks()[0].onended = () => {
      if (recording === rec) endCall();
    };
    context.createMediaStreamSource(stream).connect(node).connect(context.destination);
    await context.resume();
    rec.starting = false;
    update();
  } catch (e) {
    if (recording === rec) {
      await endCall();
      showError(e.name === 'NotAllowedError' ? new Error('Allow microphone access or type a message.') : e);
    }
  }
}

function releaseMic() {
  const rec = recording;
  recording = null;
  rec.stream?.getTracks().forEach(t => t.stop());
  rec.context?.close();
  rec.turn?.controller?.close();
}
async function endCall() {
  releaseMic();
  await cancel();
}

mic.onclick = () => recording ? endCall() : startCall();
stop.onclick = () => recording?.turn ? endTurn(recording) : cancel();
$('new').onclick = async () => {
  await cancel();
  model.reset();
  log.replaceChildren();
  input.value = '';
  if ($('intro').hidden) { $('intro').hidden = false; requestAnimationFrame(wave); }
  update();
};
input.oninput = () => { $('send').hidden = !input.value.trim(); };
input.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    input.form.requestSubmit();
  }
};
input.form.onsubmit = async e => {
  e.preventDefault();
  const value = input.value.trim();
  if (!value || input.disabled) return;
  await unlock();
  input.value = '';
  send(value);
};
function stopChat() {
  if (recording) endCall();
  else if (pending || sources.size) cancel();
}
window.addEventListener('pagehide', stopChat);
if (android) document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopChat();
});

try {
  $('androidWarning').hidden = !android;
  // On Android, wait for an explicit tap even if the GGUFs are cached.
  const files = android ? null : await cachedFiles();
  if (files) await load(files);
  else {
    chooseModel();
    status.textContent = '';
  }
} catch (err) {
  chooseModel();
  showError(err);
}
