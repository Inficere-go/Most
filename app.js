import { createSignModule } from './gestures.js';

const $ = (s) => document.querySelector(s);
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set: (k, v) => localStorage.setItem(k, JSON.stringify(v)),
};

/* ---------- Настройки ---------- */
const settings = store.get('settings', { lang: 'ru-RU', fs: 18, contrast: false });
const applySettings = () => {
  document.documentElement.style.setProperty('--fs', settings.fs + 'px');
  document.body.classList.toggle('contrast', settings.contrast);
  $('#lang').value = settings.lang;
  store.set('settings', settings);
};
$('#lang').onchange = (e) => { settings.lang = e.target.value; applySettings(); if (listening) { stopListening(); startListening(); } };
$('#fontBtn').onclick = () => { settings.fs = settings.fs >= 28 ? 16 : settings.fs + 4; applySettings(); };
$('#contrastBtn').onclick = () => { settings.contrast = !settings.contrast; applySettings(); };
applySettings();

/* ---------- Вкладки ---------- */
document.querySelectorAll('.tab').forEach((t) => t.onclick = () => {
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === t));
  document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('active', p.id === 'tab-' + t.dataset.tab));
});

/* ---------- Озвучивание (текст → речь) ---------- */
export function speak(text) {
  if (!text || !('speechSynthesis' in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = settings.lang;
  const voice = speechSynthesis.getVoices().find((v) => v.lang.replace('_', '-').startsWith(settings.lang.slice(0, 2)));
  if (voice) u.voice = voice;
  speechSynthesis.speak(u);
}

/* ---------- История ---------- */
let history = store.get('history', []);
const renderHistory = () => {
  const ul = $('#history');
  ul.innerHTML = '';
  history.slice().reverse().forEach((m) => {
    const li = document.createElement('li');
    li.className = m.who === 'me' ? 'me' : '';
    const label = m.who === 'me' ? 'Я (текст/жест)' : 'Собеседник (голос)';
    li.innerHTML = `<small></small><span></span>`;
    li.querySelector('small').textContent = `${label} · ${new Date(m.t).toLocaleTimeString()}`;
    li.querySelector('span').textContent = m.text;
    li.onclick = () => showFullscreen(m.text);
    ul.appendChild(li);
  });
};
export function addHistory(who, text) {
  history.push({ who, text, t: Date.now() });
  history = history.slice(-200);
  store.set('history', history);
  renderHistory();
}
$('#clearHistory').onclick = () => { history = []; store.set('history', history); renderHistory(); };
renderHistory();

/* ---------- Полноэкранный показ ---------- */
export function showFullscreen(text) {
  $('#fullscreenText').textContent = text;
  $('#fullscreen').hidden = false;
}
$('#fullscreen').onclick = () => { $('#fullscreen').hidden = true; };

/* ---------- Распознавание речи (речь → текст) ---------- */
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec = null, listening = false;
const caption = $('#liveCaption');

function setCaption(finalText, interim = '') {
  caption.innerHTML = '';
  caption.append(document.createTextNode(finalText));
  if (interim) {
    const s = document.createElement('span');
    s.className = 'interim';
    s.textContent = (finalText ? ' ' : '') + interim;
    caption.append(s);
  }
}

function startListening() {
  if (!SR) {
    caption.innerHTML = '<span class="hint">Ваш браузер не поддерживает распознавание речи. Используйте Chrome, Edge или Safari.</span>';
    return;
  }
  rec = new SR();
  rec.lang = settings.lang;
  rec.continuous = true;
  rec.interimResults = true;
  rec.onresult = (e) => {
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) {
        const text = r[0].transcript.trim();
        if (text) { addHistory('them', text); setCaption(text); }
      } else interim += r[0].transcript;
    }
    if (interim) setCaption('', interim);
  };
  rec.onerror = (e) => {
    if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
      listening = false;
      updateMic();
      caption.innerHTML = '<span class="hint">Нет доступа к микрофону. Разрешите его в настройках браузера.</span>';
    }
  };
  rec.onend = () => { if (listening) { try { rec.start(); } catch {} } };
  listening = true;
  rec.start();
  updateMic();
}
function stopListening() { listening = false; rec?.stop(); updateMic(); }
function updateMic() {
  $('#micBtn').classList.toggle('listening', listening);
  $('#micBtn').textContent = listening ? '⏹ Стоп' : '🎤 Слушать';
}
$('#micBtn').onclick = () => (listening ? stopListening() : startListening());
$('#flipBtn').onclick = () => caption.classList.toggle('flipped');

/* ---------- Ввод текста ---------- */
const sayTyped = () => {
  const text = $('#typeInput').value.trim();
  if (!text) return;
  speak(text);
  addHistory('me', text);
  $('#typeInput').value = '';
};
$('#speakBtn').onclick = sayTyped;
$('#typeInput').onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sayTyped(); } };

/* ---------- Быстрые фразы ---------- */
const DEFAULT_PHRASES = [
  'Здравствуйте!', 'Я не слышу. Пожалуйста, напишите или говорите в телефон.', 'Спасибо!',
  'Повторите, пожалуйста', 'Говорите медленнее, пожалуйста', 'Да', 'Нет', 'Я не понимаю',
  'Помогите, пожалуйста', 'Сколько это стоит?', 'Где находится туалет?', 'Вызовите врача',
  'Мне нужна помощь', 'Подождите минутку', 'До свидания!',
];
let phrases = store.get('phrases', DEFAULT_PHRASES);
const renderPhrases = () => {
  const grid = $('#phraseGrid');
  grid.innerHTML = '';
  phrases.forEach((p, i) => {
    const b = document.createElement('button');
    b.className = 'phrase';
    b.textContent = p;
    const del = document.createElement('span');
    del.className = 'del';
    del.textContent = '✕';
    del.title = 'Удалить';
    del.onclick = (e) => { e.stopPropagation(); phrases.splice(i, 1); store.set('phrases', phrases); renderPhrases(); };
    b.append(del);
    b.onclick = () => { speak(p); addHistory('me', p); showFullscreen(p); };
    grid.append(b);
  });
};
$('#addPhraseForm').onsubmit = (e) => {
  e.preventDefault();
  const v = $('#newPhrase').value.trim();
  if (!v) return;
  phrases.push(v);
  store.set('phrases', phrases);
  $('#newPhrase').value = '';
  renderPhrases();
};
renderPhrases();

/* ---------- Жесты ---------- */
createSignModule({ $, store, speak, addHistory });

if ('speechSynthesis' in window) speechSynthesis.onvoiceschanged = () => {};
