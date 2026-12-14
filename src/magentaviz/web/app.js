import {BrowserAudio} from './browser_audio.js';

const el = id => document.getElementById(id);
const browserAudio = new BrowserAudio();
const knobs = document.querySelectorAll('.audio-column input[type="range"]');
const videoKnobs = document.querySelectorAll('.video input[type="range"]');
const videoImage = el('video-frame');
let videoInitialized = false;
let videoEdits = {};
let videoApplyTimer;
let videoSizeLimit;
let requestedVideoDimensions;
let resizeTimer;
let commands = Promise.resolve();
let ready = false;
let playing = false;
let videoPlaying = true;
let meterFeedLive = false;
let uploadingAudio = false;
let uploadMessage = '';
const HOLD_MS = 500;
const WARNING_PEAK = 10 ** (-6 / 20);
const CLIP_PEAK = 32767 / 32768;
const meters = [
  {bar: el('input-meter'), value: 0, target: 0, warningUntil: 0, clipUntil: 0},
  {bar: el('meter'), value: 0, target: 0, warningUntil: 0, clipUntil: 0},
];

function showError(message) {
  el('error').textContent = message || '';
  el('error').hidden = !message;
}

function setMeterTargets(input, output) {
  const until = performance.now() + HOLD_MS;
  for (const [meter, target] of [[meters[0], input], [meters[1], output]]) {
    const peak = Math.max(meter.target, target);
    if (peak >= WARNING_PEAK) meter.warningUntil = until;
    if (peak >= CLIP_PEAK) meter.clipUntil = until;
    meter.target = target;
  }
}

function animateMeters(timestamp) {
  const elapsed = timestamp - (animateMeters.previous ?? timestamp);
  animateMeters.previous = timestamp;
  for (const meter of meters) {
    let alert = '';
    if (meter.target >= CLIP_PEAK || timestamp < meter.clipUntil) {
      alert = 'clip';
    } else if (meter.target >= WARNING_PEAK || timestamp < meter.warningUntil) {
      alert = 'warning';
    }
    if (meter.bar.dataset.alert !== alert) meter.bar.dataset.alert = alert;
    if (meter.value === meter.target) continue;
    const delta = meter.target - meter.value;
    const timeConstant = delta > 0 ? 32 : 180;
    const next = meter.value + delta * (1 - Math.exp(-elapsed / timeConstant));
    meter.value = Math.abs(meter.target - next) < 0.0001 ? meter.target : next;
    meter.bar.value = meter.value;
  }
  requestAnimationFrame(animateMeters);
}

const ms = value => value == null ? '—' : `${value.toFixed(1)} ms`;

const latencyChart = el('latency-chart');
let timingState;

function drawLatencyChart() {
  if (!timingState) return;
  const {width, height} = latencyChart.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  latencyChart.width = Math.round(width * ratio);
  latencyChart.height = Math.round(height * ratio);
  const ctx = latencyChart.getContext('2d');
  ctx.scale(ratio, ratio);

  const hardware = timingState.hardware_latency_ms ?? timingState.roundtrip_ms ?? 120;
  const budget = timingState.timing_budget_ms ?? 200;
  const seconds = timingState.latency_history_seconds ?? 20;
  const points = timingState.latency_history ?? [];
  const colors = getComputedStyle(latencyChart);
  const color = name => colors.getPropertyValue(name).trim();
  const ceiling = Math.ceil(Math.max(budget, hardware, ...points.map(([, value]) => value)) / 50) * 50;
  const left = 35;
  const right = width - 10;
  const top = 10;
  const bottom = height - 24;
  const y = value => bottom - value / ceiling * (bottom - top);

  ctx.font = '11px system-ui';
  ctx.fillStyle = color('--muted');
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  for (const value of [0, ceiling / 2, ceiling]) {
    ctx.fillText(value, left - 5, y(value));
    ctx.strokeStyle = color('--line');
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
  }
  ctx.textAlign = 'left';
  ctx.fillText(`${seconds}s ago`, left, height - 9);
  ctx.textAlign = 'right';
  ctx.fillText('now', right, height - 9);

  ctx.setLineDash([5, 4]);
  ctx.shadowBlur = 5 * ratio;
  for (const [value, stroke] of [[hardware, '--hardware-line'], [budget, '--budget-line']]) {
    ctx.strokeStyle = ctx.shadowColor = color(stroke);
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = ctx.fillStyle = ctx.shadowColor = color('--latency-line');
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  let previousAge;
  let x, py;
  for (const [age, value] of points) {
    x = right - age / seconds * (right - left);
    py = y(value);
    if (previousAge == null || previousAge - age > 0.35) ctx.moveTo(x, py);
    else ctx.lineTo(x, py);
    previousAge = age;
  }
  ctx.stroke();
  if (points.length) {
    ctx.beginPath();
    ctx.arc(x, py, 2, 0, Math.PI * 2);
    ctx.fill();
  }
}

new ResizeObserver(drawLatencyChart).observe(latencyChart);

function renderTiming(s) {
  const fileMode = s.params.input_mode === 'file';
  const browserOutput = s.selected_devices.output_device === 'browser';
  const turnaround = s.frame_turnaround_p95_ms;
  const deadline = s.reply_deadline_ms;
  const headroom = deadline == null || turnaround == null ? null : deadline - turnaround;
  const latencyLabel = browserOutput ? 'browser round trip' : 'hardware latency';
  el('hardware-label').textContent = s.hardware_latency_calibrated
    ? `Calibrated ${latencyLabel}` : `${latencyLabel} estimate`;
  el('latency-io-label').textContent = browserOutput ? 'Browser estimate' : 'Hardware estimate';
  el('applied-io').textContent = ms(s.hardware_latency_ms ?? s.roundtrip_ms ?? 120);
  el('latency-series-label').textContent = fileMode ? 'Frame round trip' : 'Estimated total round trip';
  el('latency-budget-label').textContent = `${s.timing_budget_ms ?? 200} ms model budget`;
  el('frame-turnaround').textContent = ms(turnaround);
  el('deadline-headroom').textContent = headroom < 0 ? `${ms(-headroom)} over` : ms(headroom);
  el('deadline-headroom').dataset.over = headroom < 0;
  timingState = s;
  drawLatencyChart();
}

// Alpha = position^0.35 puts 0.5 at 14% of the track and 0.8 at 53%.
const alphaExponent = 0.35;
const maxSmoothing = 0.98;

function describeVideoSlider(knob, value) {
  const setting = knob.id === 'video_alpha' ? 'Alpha' : 'Smoothing';
  knob.setAttribute('aria-valuetext', `${setting} ${value.toFixed(2)}`);
}

function debouncedEdits(status) {
  let changes = {};
  let timer;
  let revision = 0;
  let localStatus = '';
  let remoteStatus = 'Applied';
  const invalidFields = new Map();

  function paint() {
    status.textContent = invalidFields.values().next().value || localStatus || remoteStatus;
    status.dataset.pending = status.textContent !== 'Applied';
  }

  return {
    stage(key, value, validation = '') {
      if (validation) {
        delete changes[key];
        invalidFields.set(key, validation);
      } else {
        changes[key] = value;
        invalidFields.delete(key);
      }
      clearTimeout(timer);
      const editRevision = ++revision;
      localStatus = Object.keys(changes).length ? 'Tuning…' : '';
      paint();
      if (!localStatus) return;
      timer = setTimeout(async () => {
        const payload = changes;
        changes = {};
        const saved = await control(payload);
        if (editRevision === revision) {
          localStatus = saved ? '' : 'Update failed';
          paint();
        }
      }, 1000);
    },
    update(message) {
      remoteStatus = message;
      paint();
    },
  };
}

const musicEditor = debouncedEdits(el('edit-status'));
const videoEditor = debouncedEdits(el('video-prompt-status'));

function setPlaybackIcon(id, label, active) {
  const button = el(id);
  button.dataset.playing = active;
  button.setAttribute('aria-label', `${active ? 'Pause' : 'Play'} ${label}`);
}

const pendingOptions = new Set();

function renderDevice(kind, devices, selected, disabled) {
  const select = el(`${kind}-device`);
  const choices = devices.filter(device => device[kind]);
  const signature = JSON.stringify(choices);
  if (select.dataset.choices !== signature) {
    select.replaceChildren(new Option('System default', ''), ...choices.map(device =>
      new Option(device.host ? `${device.name} (${device.host})` : device.name, device.id)));
    select.dataset.choices = signature;
  }
  if (!pendingOptions.has(select.id)) {
    select.value = selected ?? '';
    if (select.selectedIndex < 0) select.value = '';
  }
  select.disabled = disabled || pendingOptions.has(select.id);
}

function renderVideo(s) {
  const enabled = s.video_enabled;
  const enableControl = el('video-enabled');
  if (!pendingOptions.has(enableControl.id)) enableControl.checked = enabled;
  enableControl.disabled = pendingOptions.has(enableControl.id);

  const settings = s.video_settings;
  const sizeControl = el('video-size');
  if (!pendingOptions.has(sizeControl.id)) sizeControl.value = s.video_size_limit;
  sizeControl.disabled = pendingOptions.has(sizeControl.id);
  if (s.video_size_limit !== videoSizeLimit) {
    videoSizeLimit = s.video_size_limit;
    requestedVideoDimensions = settings.video_dimensions;
    updateVideoSize();
  }

  el('video-model').textContent = s.video_model ?? (enabled ? 'loading…' : 'disabled');
  el('video').hidden = !enabled;
  const transport = el('video-transport');
  transport.hidden = !enabled;
  transport.disabled = !s.video_model;
  videoPlaying = settings.video_playing;
  setPlaybackIcon('video-transport', 'video', videoPlaying);
  const videoStatus = el('video-status');
  const fps = s.video_fps ?? 0;
  const live = s.video === 'Live' && s.play && videoPlaying && fps > 0;
  const dimensions = videoImage.naturalWidth
    ? [videoImage.naturalWidth, videoImage.naturalHeight] : settings.video_dimensions;
  videoStatus.dataset.live = live;
  videoStatus.textContent = live ? `${dimensions.join('x')} @ ${fps}fps`
    : s.video === 'Live' ? (s.play ? 'Waiting for frames' : 'Paused') : s.video;

  el('video_prompt').closest('.video-controls').hidden = !enabled;
  if (!videoInitialized) {
    el('video_prompt').value = settings.video_prompt;
    el('video_negative_prompt').value = settings.video_negative_prompt;
    el('video_alpha').value = 100 * settings.video_alpha ** (1 / alphaExponent);
    el('video_smoothing').value = 100 * (1 - settings.video_smoothing / maxSmoothing);
    for (const knob of videoKnobs) describeVideoSlider(knob, settings[knob.id]);
    videoInitialized = true;
  }
  videoEditor.update(s.video_error || s.video_prompt_error || (s.video_prompt_pending ? 'Preparing prompt…' : 'Applied'));

  if (enabled && s.video_has_frame) {
    if (!videoImage.hasAttribute('src')) videoImage.src = '/api/video.mjpg';
    videoImage.hidden = false;
  } else if (!enabled || s.video_error) {
    videoImage.removeAttribute('src');
    videoImage.hidden = true;
  }
}

function render(s) {
  el('music-model').textContent = s.music_model ?? 'unavailable';
  renderVideo(s);
  if (!ready) {
    for (const id of ['prompt', 'role']) el(id).value = s.params[id];
    for (const knob of knobs) {
      knob.value = knob.id === 'top_k' ? topKPosition(s.params.top_k) : s.params[knob.id];
      labelKnob(knob);
    }
    ready = true;
  }
  musicEditor.update(s.model_settings_error || (s.model_settings_pending ? 'Waiting for Magenta…' : 'Applied'));
  playing = s.play;
  const inputMode = s.params.input_mode;
  const fileMode = inputMode === 'file';
  el('input-mode').value = inputMode ?? 'mic';
  el('input-mode').disabled = inputMode == null;
  el('file-input').hidden = !fileMode;
  el('audio-file').disabled = uploadingAudio || s.uploading_audio === true;
  el('audio-file-status').textContent = uploadMessage || s.audio_file_name || 'Choose a file to start.';
  el('monitor-input').checked = s.params.monitor_input === true;
  el('monitor-input').disabled = s.params.monitor_input == null || s.calibrating;
  const musicLive = s.phase === 'Playing' && s.play;
  const musicPaused = s.phase === 'Stopped' || (s.phase === 'Playing' && !s.play);
  el('phase').textContent = musicLive ? `${(s.sample_rate_hz ?? 48000) / 1000} kHz`
    : musicPaused ? 'Paused' : s.phase;
  el('phase').dataset.live = musicLive;
  const browserOutput = s.selected_devices.output_device === 'browser';
  const browserBuffer = el('browser-buffer');
  el('browser-buffer-control').hidden = !browserOutput;
  if (!browserBuffer.options.length) {
    browserBuffer.replaceChildren(...s.browser_buffer_options_ms.map(ms => new Option(`${ms} ms`, ms)));
  }
  if (!pendingOptions.has(browserBuffer.id)) browserBuffer.value = s.browser_buffer_ms;
  browserBuffer.disabled = s.calibrating || pendingOptions.has(browserBuffer.id);
  browserAudio.setBuffer(s.browser_buffer_ms);
  browserAudio.setEnabled(browserOutput);
  setPlaybackIcon('transport', 'music', playing && !browserAudio.needsGesture);
  if (playing && browserAudio.needsGesture) {
    el('phase').textContent = 'Click music to enable browser audio';
    el('phase').dataset.live = false;
  }
  el('transport').disabled = false;
  el('calibrate').disabled = !s.can_calibrate;
  el('calibration-help').textContent = browserOutput
    ? 'Play the tab through speakers the selected mic can hear, or use a loopback cable.'
    : 'Route output back to the microphone input. Playback restarts after calibration.';
  const scheduled = s.roundtrip_ms != null;
  el('calibration-status').textContent = s.calibrating
    ? s.phase === 'Measuring round trip' ? 'Listening for test clicks…' : 'Preparing calibration…'
    : s.calibration_spread_ms != null
      ? `${ms(s.calibration_spread_ms)} spread across test clicks`
      : '';
  el('calibration-status').hidden = !el('calibration-status').textContent;
  renderTiming(s);
  el('microphone-device').hidden = fileMode;
  for (const kind of ['input', 'output']) {
    renderDevice(kind, s.audio_devices, s.selected_devices[`${kind}_device`],
      kind === 'input' && !!s.audio_device_error);
  }
  if (!meterFeedLive) setMeterTargets(s.input_peak, s.peak);
  el('queued-ms').textContent = s.phase === 'Playing'
    ? scheduled ? `${s.queued_ms} ms` : `${s.queued_ms} / ${s.target_ms} ms`
    : '—';
  el('late-frames').textContent = scheduled ? s.late_frames : '—';
  el('underruns').textContent = s.underruns;
  el('host-xruns').textContent = s.host_xruns;
  el('dropped').textContent = s.dropped;
  showError(s.error || (browserOutput && fileMode ? '' : s.audio_device_error));
}

function control(change) {
  commands = commands.then(async () => {
    const response = await fetch('/api/control', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(change),
    });
    const value = await response.json();
    if (!response.ok) throw new Error(value.error);
    render(value);
    return true;
  }).catch(err => {
    showError(err.message);
    return false;
  });
  return commands;
}

function viewportDimensions(size) {
  const edges = [window.innerWidth, window.innerHeight].map(edge => Math.max(1, edge));
  const scale = size / Math.max(...edges);
  return edges.map(edge => Math.max(32, Math.round(edge * scale / 32) * 32));
}

async function changeOption(id, changes) {
  pendingOptions.add(id);
  el(id).disabled = true;
  await control(changes);
  pendingOptions.delete(id);
}

function updateVideoSize() {
  if (!videoSizeLimit || pendingOptions.has('video-size')) return;
  const dimensions = viewportDimensions(videoSizeLimit);
  if (dimensions.every((edge, index) => edge === requestedVideoDimensions?.[index])) return;
  requestedVideoDimensions = dimensions;
  control({video_dimensions: dimensions});
}

window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(updateVideoSize, 250);
});

const drawer = el('controls-drawer');
const drawerToggle = el('drawer-toggle');

function setDrawerOpen(open) {
  drawer.hidden = !open;
  drawerToggle.setAttribute('aria-expanded', String(open));
  drawerToggle.setAttribute('aria-label', open ? 'Hide controls' : 'Show controls');
}

drawerToggle.addEventListener('click', () => setDrawerOpen(drawer.hidden));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !drawer.hidden) {
    setDrawerOpen(false);
    drawerToggle.focus();
  }
});

async function poll() {
  try {
    const response = await fetch('/api/status');
    if (!response.ok) throw new Error('The local player is unavailable.');
    render(await response.json());
  } catch {
    el('phase').textContent = 'Disconnected';
    el('phase').dataset.live = false;
    el('transport').disabled = true;
    for (const id of ['video-transport', 'video-enabled', 'video-size', 'input-device', 'output-device', 'browser-buffer']) {
      el(id).disabled = true;
    }
    el('input-mode').disabled = true;
    el('audio-file').disabled = true;
    el('monitor-input').disabled = true;
    el('calibrate').disabled = true;
    if (!meterFeedLive) setMeterTargets(0, 0);
  }
  setTimeout(poll, 250);
}

// 1024 = 2^10. The logarithmic track gives each doubling the same travel.
function topKPosition(value) {
  return Math.round(Math.log2(value === -1 ? 1024 : value) * 100);
}

function knobValue(knob) {
  const value = Number(knob.value);
  return knob.id === 'top_k' ? Math.round(2 ** (value / 100)) : value;
}

function labelKnob(knob) {
  const value = knobValue(knob);
  if (knob.id === 'top_k') {
    const label = value === 1024 ? 'All' : String(value);
    knob.nextElementSibling.value = label;
    knob.setAttribute('aria-valuetext', label === 'All' ? 'All 1024 candidates' : label);
    return;
  }
  const unit = knob.id === 'input_gain_db' ? ' dB' : '';
  knob.nextElementSibling.value = knob.id === 'volume' ? `${Math.round(value * 100)}%` : value + unit;
}

async function uploadAudio(file) {
  uploadingAudio = true;
  uploadMessage = 'Preparing audio…';
  el('audio-file-status').textContent = uploadMessage;
  el('audio-file').disabled = true;
  try {
    const rate = 48000;
    const context = new OfflineAudioContext(2, 1, rate);
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    const left = decoded.getChannelData(0);
    const right = decoded.numberOfChannels > 1 ? decoded.getChannelData(1) : left;
    const chunks = [];
    for (let start = 0; start < decoded.length; start += rate) {
      const count = Math.min(rate, decoded.length - start);
      const view = new DataView(new ArrayBuffer(count * 4));
      for (let i = 0; i < count; i++) {
        view.setInt16(i * 4, Math.max(-32768, Math.min(32767, Math.round(left[start + i] * 32768))), true);
        view.setInt16(i * 4 + 2, Math.max(-32768, Math.min(32767, Math.round(right[start + i] * 32768))), true);
      }
      chunks.push(view.buffer);
    }
    if (el('input-mode').value !== 'file') {
      uploadMessage = '';
      return;
    }
    uploadMessage = 'Uploading audio…';
    el('audio-file-status').textContent = uploadMessage;
    const response = await fetch('/api/audio-file', {
      method: 'POST', headers: {'X-Audio-Name': encodeURIComponent(file.name)},
      body: new Blob(chunks, {type: 'application/octet-stream'}),
    });
    const state = await response.json();
    if (!response.ok) throw new Error(state.error);
    uploadMessage = '';
    uploadingAudio = false;
    render(state);
  } catch (error) {
    uploadMessage = error.name === 'EncodingError' ? 'The browser could not decode this audio file.' : error.message;
    el('audio-file-status').textContent = uploadMessage;
  } finally {
    uploadingAudio = false;
  }
}

for (const kind of ['input', 'output']) {
  const id = `${kind}-device`;
  el(id).addEventListener('change', async event => {
    const index = event.target.value;
    if (index === 'browser') {
      try {
        await browserAudio.unlock();
      } catch (error) {
        showError(error.message);
      }
    }
    const device = index === 'browser' ? index : index === '' ? null : Number(index);
    changeOption(id, {[`${kind}_device`]: device});
  });
}
el('browser-buffer').addEventListener('change', event => {
  changeOption('browser-buffer', {browser_buffer_ms: Number(event.target.value)});
});
el('video-enabled').addEventListener('change', event => {
  changeOption('video-enabled', {video_enabled: event.target.checked});
});
el('video-size').addEventListener('change', async event => {
  const size = Number(event.target.value);
  await changeOption('video-size', {video_size: size, video_dimensions: viewportDimensions(size)});
  updateVideoSize();
});
el('input-mode').addEventListener('change', event => {
  control({input_mode: event.target.value});
});
el('monitor-input').addEventListener('change', event => {
  control({monitor_input: event.target.checked});
});
el('audio-file').addEventListener('change', event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (file && !uploadingAudio) uploadAudio(file);
});
el('transport').addEventListener('click', async () => {
  el('transport').disabled = true;
  const enableAudio = browserAudio.needsGesture;
  const play = !playing || enableAudio;
  if (enableAudio) {
    try {
      await browserAudio.unlock();
    } catch (error) {
      showError(error.message);
      el('transport').disabled = false;
      return;
    }
  }
  if (!(await control({play}))) el('transport').disabled = false;
  if (!play) browserAudio.clear();
});
videoImage.addEventListener('error', () => {
  videoImage.removeAttribute('src');
  videoImage.hidden = true;
});
el('video-transport').addEventListener('click', () => {
  el('video-transport').disabled = true;
  control({video_playing: !videoPlaying});
});
el('video_prompt').addEventListener('input', () => {
  const prompt = el('video_prompt').value.trim();
  videoEditor.stage('video_prompt', prompt, prompt ? '' : 'Enter an image prompt');
});
el('video_negative_prompt').addEventListener('input', event => {
  videoEditor.stage('video_negative_prompt', event.target.value.trim());
});
for (const knob of videoKnobs) {
  knob.addEventListener('input', () => {
    const position = Number(knob.value) / 100;
    const value = knob.id === 'video_alpha'
      ? position ** alphaExponent : maxSmoothing * (1 - position);
    describeVideoSlider(knob, value);
    videoEdits[knob.id] = value;
    if (videoApplyTimer != null) return;
    videoApplyTimer = setTimeout(() => {
      control(videoEdits);
      videoEdits = {};
      videoApplyTimer = null;
    }, 100);
  });
}
el('calibrate').addEventListener('click', async () => {
  el('calibrate').disabled = true;
  try {
    if (browserAudio.needsGesture) await browserAudio.unlock();
  } catch (error) {
    showError(error.message);
    el('calibrate').disabled = false;
    return;
  }
  if (!(await control({calibrate: true}))) el('calibrate').disabled = false;
});
el('prompt').addEventListener('input', event => musicEditor.stage('prompt', event.target.value));
el('role').addEventListener('change', event => musicEditor.stage('role', event.target.value));
for (const knob of knobs) {
  if (knob.id === 'volume' || knob.id === 'input_gain_db') {
    knob.addEventListener('input', () => labelKnob(knob));
    knob.addEventListener('change', () => control({[knob.id]: Number(knob.value)}));
  } else {
    knob.addEventListener('input', () => {
      labelKnob(knob);
      musicEditor.stage(knob.id, knobValue(knob));
    });
  }
}

const meterFeed = new EventSource('/api/meters');
meterFeed.onmessage = event => {
  setMeterTargets(...JSON.parse(event.data));
  meterFeedLive = true;
};
meterFeed.onerror = () => { meterFeedLive = false; };
requestAnimationFrame(animateMeters);
poll();
