// Распознавание жестов: MediaPipe Hand Landmarker + классификатор k ближайших соседей,
// обучаемый на жестах самого пользователя прямо в браузере.

const MP_VERSION = '0.10.14';
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const SAMPLES_PER_RECORDING = 40;   // кадров за одну запись
const K = 7;                        // соседей в kNN
const MIN_CONFIDENCE = 0.7;         // доля голосов для принятия решения
const STABLE_FRAMES = 8;            // сколько кадров подряд жест должен держаться
const IDLE_LABEL = '_';             // «пустой» жест, который игнорируется

const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20],
];

/** Вектор одной руки: 20 точек относительно запястья, нормированные по размеру руки + положение запястья в кадре. */
function handVector(lm) {
  const w = lm[0];
  const pts = lm.slice(1).map((p) => [p.x - w.x, p.y - w.y, p.z - w.z]);
  const scale = Math.max(...pts.map((p) => Math.hypot(...p))) || 1;
  return [...pts.flatMap((p) => p.map((v) => v / scale)), w.x, w.y];
}
const HAND_LEN = 20 * 3 + 2;

/** Признаки кадра: левая рука + правая рука (нулями, если руки нет). */
function frameFeatures(result) {
  const slots = { Left: null, Right: null };
  result.landmarks.forEach((lm, i) => {
    const side = result.handedness?.[i]?.[0]?.categoryName ?? (i ? 'Right' : 'Left');
    if (!slots[side]) slots[side] = handVector(lm);
    else slots[side === 'Left' ? 'Right' : 'Left'] ??= handVector(lm);
  });
  const zero = new Array(HAND_LEN).fill(0);
  return [...(slots.Left ?? zero), ...(slots.Right ?? zero)];
}

function dist2(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
  return s;
}

function classify(dataset, vec) {
  const all = [];
  for (const [label, samples] of Object.entries(dataset)) {
    for (const s of samples) all.push([dist2(s, vec), label]);
  }
  if (!all.length) return null;
  all.sort((a, b) => a[0] - b[0]);
  const k = Math.min(K, all.length);
  const votes = {};
  for (let i = 0; i < k; i++) votes[all[i][1]] = (votes[all[i][1]] || 0) + 1;
  const [label, n] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
  return { label, confidence: n / k };
}

export function createSignModule({ $, store, speak, addHistory }) {
  const video = $('#video'), canvas = $('#overlay'), ctx = canvas.getContext('2d');
  const status = (t) => { $('#camStatus').textContent = t; };

  let dataset = store.get('signs', {});
  let landmarker = null, stream = null, running = false, lastTime = -1;
  let recording = null;               // { label, samples: [] }
  let recognizing = false;
  let recent = [], lastEmitted = null, noHandFrames = 0;
  let words = [];

  const saveDataset = () => {
    try { store.set('signs', dataset); }
    catch { alert('Хранилище браузера переполнено. Удалите часть жестов или сделайте экспорт.'); }
  };

  /* ----- Список обученных жестов ----- */
  function renderSigns() {
    const ul = $('#signList');
    ul.innerHTML = '';
    const entries = Object.entries(dataset);
    if (!entries.length) {
      ul.innerHTML = '<li class="muted">Пока нет обученных жестов</li>';
    }
    for (const [label, samples] of entries) {
      const li = document.createElement('li');
      li.append(`${label === IDLE_LABEL ? '(пусто)' : label} · ${samples.length}`);
      const del = document.createElement('button');
      del.textContent = '✕';
      del.title = 'Удалить жест';
      del.onclick = () => { delete dataset[label]; saveDataset(); renderSigns(); };
      li.append(del);
      ul.append(li);
    }
    $('#recognizeBtn').disabled = !stream || !entries.length;
  }

  /* ----- Предложение из распознанных слов ----- */
  function renderSentence() {
    const el = $('#sentence');
    if (words.length) el.textContent = words.join(' ');
    else el.innerHTML = '<span class="hint">Распознанные слова появятся здесь</span>';
  }
  $('#sentenceSpeak').onclick = () => {
    if (!words.length) return;
    const text = words.join(' ');
    speak(text);
    addHistory('me', text);
    words = [];
    renderSentence();
  };
  $('#sentenceUndo').onclick = () => { words.pop(); renderSentence(); };
  $('#sentenceClear').onclick = () => { words = []; renderSentence(); };

  /* ----- Загрузка модели и камера ----- */
  async function loadLandmarker() {
    status('Загрузка модели распознавания рук…');
    const { FilesetResolver, HandLandmarker } = await import(`${MP_BASE}/vision_bundle.mjs`);
    const fileset = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: 'VIDEO', numHands: 2,
      minHandDetectionConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try { return await HandLandmarker.createFromOptions(fileset, opts('GPU')); }
    catch { return await HandLandmarker.createFromOptions(fileset, opts('CPU')); }
  }

  async function startCamera() {
    $('#camBtn').disabled = true;
    try {
      landmarker ??= await loadLandmarker();
      status('Запрос доступа к камере…');
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
      });
      video.srcObject = stream;
      await video.play();
      running = true;
      status('Камера включена');
      $('#camBtn').textContent = '⏹ Выключить камеру';
      $('#recordBtn').disabled = false;
      renderSigns();
      requestAnimationFrame(loop);
    } catch (e) {
      console.error(e);
      status('Ошибка: ' + (e.name === 'NotAllowedError' ? 'нет доступа к камере' : e.message));
    } finally {
      $('#camBtn').disabled = false;
    }
  }

  function stopCamera() {
    running = false;
    recognizing = false;
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    $('#prediction').textContent = '';
    $('#camBtn').textContent = '📷 Включить камеру';
    $('#recordBtn').disabled = true;
    $('#recognizeBtn').textContent = '▶ Распознавать';
    status('Камера выключена');
    renderSigns();
  }

  $('#camBtn').onclick = () => (stream ? stopCamera() : startCamera());

  $('#recognizeBtn').onclick = () => {
    recognizing = !recognizing;
    recent = []; lastEmitted = null;
    $('#recognizeBtn').textContent = recognizing ? '⏸ Пауза' : '▶ Распознавать';
    if (!recognizing) $('#prediction').textContent = '';
  };

  $('#recordBtn').onclick = () => {
    const label = $('#signLabel').value.trim();
    if (!label) { $('#signLabel').focus(); return; }
    let left = 3;
    $('#recordBtn').disabled = true;
    const tick = () => {
      if (left > 0) { $('#prediction').textContent = `Приготовьтесь… ${left--}`; setTimeout(tick, 700); return; }
      $('#prediction').textContent = `⏺ «${label === IDLE_LABEL ? 'пусто' : label}»`;
      recording = { label, samples: [] };
    };
    tick();
  };

  /* ----- Рисование ----- */
  function draw(result) {
    if (canvas.width !== video.videoWidth) { canvas.width = video.videoWidth; canvas.height = video.videoHeight; }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const W = canvas.width, H = canvas.height;
    for (const lm of result.landmarks) {
      ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 3;
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.beginPath(); ctx.moveTo(lm[a].x * W, lm[a].y * H); ctx.lineTo(lm[b].x * W, lm[b].y * H); ctx.stroke();
      }
      ctx.fillStyle = '#22c55e';
      for (const p of lm) { ctx.beginPath(); ctx.arc(p.x * W, p.y * H, 4, 0, Math.PI * 2); ctx.fill(); }
    }
    if (recording) {
      ctx.fillStyle = '#22c55e';
      ctx.fillRect(0, H - 8, (recording.samples.length / SAMPLES_PER_RECORDING) * W, 8);
    }
  }

  /* ----- Основной цикл ----- */
  function loop() {
    if (!running) return;
    if (video.readyState >= 2 && video.currentTime !== lastTime) {
      lastTime = video.currentTime;
      const result = landmarker.detectForVideo(video, performance.now());
      draw(result);
      const hasHands = result.landmarks.length > 0;
      const vec = frameFeatures(result);

      if (recording) {
        // «Пустой» жест можно записывать и без рук в кадре
        if (hasHands || recording.label === IDLE_LABEL) recording.samples.push(vec.map((v) => +v.toFixed(3)));
        if (recording.samples.length >= SAMPLES_PER_RECORDING) {
          (dataset[recording.label] ??= []).push(...recording.samples);
          saveDataset();
          $('#prediction').textContent = `✔ Записано: ${recording.label}`;
          setTimeout(() => { if (!recognizing) $('#prediction').textContent = ''; }, 1500);
          recording = null;
          $('#recordBtn').disabled = false;
          renderSigns();
        }
      } else if (recognizing) {
        recognize(hasHands, vec);
      }
    }
    requestAnimationFrame(loop);
  }

  function recognize(hasHands, vec) {
    if (!hasHands && !dataset[IDLE_LABEL]) {
      // Руки опущены — можно снова показать тот же жест
      if (++noHandFrames > 5) { lastEmitted = null; recent = []; $('#prediction').textContent = ''; }
      return;
    }
    noHandFrames = 0;
    const res = classify(dataset, vec);
    if (!res) return;
    const label = res.confidence >= MIN_CONFIDENCE ? res.label : null;
    $('#prediction').textContent = label && label !== IDLE_LABEL ? `${label} ${Math.round(res.confidence * 100)}%` : '…';

    recent.push(label);
    if (recent.length > STABLE_FRAMES) recent.shift();
    const stable = recent.length === STABLE_FRAMES && recent.every((l) => l === label);
    if (!stable) return;
    if (label === IDLE_LABEL || label === null) { if (label === IDLE_LABEL) lastEmitted = null; return; }
    if (label !== lastEmitted) {
      lastEmitted = label;
      words.push(label);
      renderSentence();
      if (navigator.vibrate) navigator.vibrate(60);
    }
  }

  /* ----- Импорт / экспорт ----- */
  $('#exportBtn').onclick = () => {
    const blob = new Blob([JSON.stringify(dataset)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'zhesty.json';
    a.click();
    URL.revokeObjectURL(a.href);
  };
  $('#importInput').onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      for (const [label, samples] of Object.entries(data)) {
        if (!Array.isArray(samples) || samples.some((s) => !Array.isArray(s) || s.length !== HAND_LEN * 2)) throw new Error('bad');
        (dataset[label] ??= []).push(...samples);
      }
      saveDataset();
      renderSigns();
    } catch { alert('Не удалось прочитать файл жестов'); }
    e.target.value = '';
  };
  $('#resetSigns').onclick = () => {
    if (confirm('Удалить все обученные жесты?')) { dataset = {}; saveDataset(); renderSigns(); }
  };

  renderSigns();
  renderSentence();
}
