/* SignPath online: the same pages as web/app.js, but the camera, hand tracking and
   recognition run in the visitor's browser (camera.js, recognizer.js) instead of on a server. */
import { Camera } from "./camera.js";
import { loadModels } from "./recognizer.js";
import { LETTER_HOW, WORD_HOW, handSVG } from "./examples.js";

const $ = (s) => document.querySelector(s);
const view = $("#view");
const cameraPanel = $("#camera-panel");
const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pick = (a) => a[Math.floor(Math.random() * a.length)];
const pretty = (s) => s === "THANKYOU" ? "THANK YOU" : s;

const state = { health: null, models: null, camera: null, token: 0, onEvent: null, onState: null };

/* ---------- progress in this browser ---------- */
const KEY = "signpath-progress-v1";
function prog() { try { return JSON.parse(localStorage.getItem(KEY)) || { letters: {}, words: {} }; } catch { return { letters: {}, words: {} }; } }
function mark(kind, item, ok) {
  const p = prog(); const s = (p[kind][item] ||= { tries: 0, correct: 0 });
  s.tries += 1; if (ok) s.correct += 1;
  try { localStorage.setItem(KEY, JSON.stringify(p)); } catch { /* ignore */ }
}
const learned = (kind, item) => (prog()[kind][item] || {}).correct > 0;

/* ---------- camera ---------- */
function setChip(sel, cls, text) { const c = $(sel); c.className = `chip ${cls}`; c.textContent = text; }

function handle(d) {
  const msg = $("#video-msg"), retry = $("#retry");
  if (d.running) { setChip("#chip-camera", "on", d.fps ? `Camera on · ${Math.round(d.fps)} fps` : "Camera on"); msg.classList.add("hidden"); }
  else {
    setChip("#chip-camera", d.error ? "err" : "off", d.error ? "Camera error" : "Starting camera…");
    msg.classList.remove("hidden"); $("#video-text").textContent = d.error || d.status; retry.classList.toggle("hidden", !d.error);
  }
  const r = d.result || {};
  setChip("#chip-hand", r.hand ? "on" : "off", r.hand ? "Hand detected" : "No hand");
  if (d.running && state.onState) state.onState(r);
  if (d.event && state.onEvent) state.onEvent(d.event);
}
function stopCamera() { state.camera.stop(); }
function useCamera(slot, mode, onEvent, onState) {
  slot.appendChild(cameraPanel);
  cameraPanel.classList.remove("hidden");
  setMode(mode); state.onEvent = onEvent; state.onState = onState || null;
  resetCamera();
  // Moving the panel to another page pauses the video in some browsers.
  if (state.camera.running) $("#video").play().catch(() => {}); else state.camera.start();
}
function setMode(mode) { state.camera.mode = mode; }
function resetCamera() { state.camera.reset(); }

/* ---------- shared bits ---------- */
function shell(title, lead, left) {
  view.innerHTML = `
    <div class="page-head"><div><h1>${title}</h1><p class="lead">${lead}</p></div></div>
    <div class="practice"><div class="stack">${left}</div>
      <div class="stack"><div id="cam-slot"></div><div id="result"></div></div></div>`;
  return $("#cam-slot");
}
function resultHTML(kind, read, title, text) {
  return `<div class="result ${kind}"><div><div class="label">Model read</div><div class="read-letter" style="${read && read.length > 2 ? "font-size:1.4rem;padding:10px" : ""}">${read ? esc(read) : "–"}</div></div>
    <div><h3>${title}</h3><p>${text}</p></div></div>`;
}
function notReady(what) {
  view.innerHTML = `<div class="card"><h2>${what} model could not be loaded</h2><p>Check your internet connection, then reload the page.</p>
    <p><button class="btn" id="reload">Reload</button></p></div>`;
  $("#reload").onclick = () => location.reload();
}
const drawings = {};
function letterImg(l) {
  const hand = (drawings[l] ||= state.models.letters.model.typical(l));
  return `<div class="hand-example">${hand ? handSVG(hand) : ""}<p>${esc(LETTER_HOW[l] || "")}</p></div>`;
}
const videoLink = (s) => `https://www.youtube.com/results?search_query=${encodeURIComponent(`${pretty(s).toLowerCase()} american sign language`)}`;
const wordHow = (s) => `<div class="example-box text"><p>${esc(WORD_HOW[s] || "Watch a video of this sign, then copy the movement.")}</p>
  <a class="btn ghost" href="${videoLink(s)}" target="_blank" rel="noopener">Find a video of this sign</a></div>`;

/* ---------- pages ---------- */
function pageHome() {
  const h = state.health;
  const ok = (r) => r ? '<span class="status-ok">ready ✓</span>' : '<span class="status-no">not available</span>';
  view.innerHTML = `
    <section class="hero card"><div>
      <span class="pill">Learning platform</span>
      <h1>Learn sign language with <span class="grad">SignPath</span></h1>
      <p class="lead">See how a sign is made, copy it in front of your webcam, and get instant feedback. Your video stays on your device.</p>
      <div class="row"><a class="btn big" href="#/letters">Learn letters</a><a class="btn big secondary" href="#/words">Learn word signs</a></div>
    </div><div class="hero-art">🤟</div></section>
    <div class="steps">
      <div class="card"><h3>🔤 Letters</h3><p>${h.letters.letters.length || 0} letters · model ${ok(h.letters.ready)}</p></div>
      <div class="card"><h3>🙌 Word signs</h3><p>${h.words.signs.length || 0} signs · model ${ok(h.words.ready)}</p></div>
      <div class="card"><h3>🏁 Test yourself</h3><p>Mixed letters and signs with no example shown.</p></div>
    </div>`;
}

function pageLetters(token) {
  const h = state.health.letters;
  if (!h.ready) return notReady("Letter");
  let target = h.letters[0];
  const slot = shell("Learn letters", "Pick a letter, copy the example handshape, and hold it steady until the model reads it.", `
    <div class="card"><div class="letter-picker" id="picker">${h.letters.map((l) => `<button data-l="${l}">${l}</button>`).join("")}</div></div>
    <div class="card target-card"><div class="label">Sign this letter</div>
      <div class="target-letter" id="target"></div><div class="example-box" id="ex"></div></div>`);
  const result = $("#result");
  function set(l) {
    target = l;
    $("#target").textContent = l; $("#ex").innerHTML = letterImg(l);
    document.querySelectorAll("#picker button").forEach((b) => { b.classList.toggle("active", b.dataset.l === l); b.style.borderColor = learned("letters", b.dataset.l) ? "var(--good)" : ""; });
    result.innerHTML = resultHTML("", null, `Sign ${l}`, "Hold the handshape steady: 9 of 11 frames must agree.");
    resetCamera();
  }
  $("#picker").onclick = (e) => { const l = e.target.dataset && e.target.dataset.l; if (l) set(l); };
  set(target);
  useCamera(slot, "letters", (e) => {
    if (token !== state.token || e.kind !== "letter") return;
    const ok = e.letter === target; mark("letters", target, ok);
    result.innerHTML = ok ? resultHTML("good", e.letter, "Correct ✓", "Well done. Pick the next letter.")
      : resultHTML("bad", e.letter, "Not yet", `The model read <b>${esc(e.letter)}</b>. Compare with the example and try again. Lower your hand between tries.`);
  }, (r) => { $("#live-hint").textContent = r.hand && r.leading ? `Reading: ${r.leading} (${Math.round(r.agreement * 100)}% of 11 frames, needs 80%)` : "Show one hand inside the frame."; });
}

function pageWords(token) {
  const h = state.health.words;
  if (!h.ready) return notReady("Word-sign");
  const want = decodeURIComponent((location.hash.split("?")[1] || "").replace("sign=", ""));
  let target = h.signs.includes(want) ? want : h.signs[0];
  const slot = shell("Learn word signs", "Read how the sign is made, then raise your hands, make the sign, and lower your hands. The whole movement is checked.", `
    <div class="card"><input class="search" id="find" placeholder="Search ${h.signs.length.toLocaleString()} signs…" autocomplete="off"><div class="sign-list" id="list"></div></div>
    <div class="card target-card"><div class="label">Sign this word</div>
      <div class="word-target" id="target"></div><div id="ex"></div></div>`);
  const result = $("#result");
  function list(q) {
    const items = h.signs.filter((s) => !q || s.includes(q.toUpperCase().replace(/[^A-Z]/g, ""))).slice(0, 80);
    $("#list").innerHTML = items.map((s) => `<button data-s="${esc(s)}" class="${s === target ? "active" : ""} ${learned("words", s) ? "done" : ""}">${esc(pretty(s))}</button>`).join("");
  }
  function set(s) {
    target = s; $("#target").textContent = pretty(s); $("#ex").innerHTML = wordHow(s); list($("#find").value);
    result.innerHTML = resultHTML("", null, `Sign ${esc(pretty(s))}`, "Start with your hands down, sign, then lower your hands to finish.");
    resetCamera();
  }
  $("#find").oninput = (e) => list(e.target.value);
  $("#list").onclick = (e) => { const s = e.target.dataset && e.target.dataset.s; if (s) set(s); };
  set(target);
  useCamera(slot, "words", (e) => {
    if (token !== state.token) return;
    if (e.kind !== "word") return;
    const rank = e.top.findIndex((t) => t.sign === target);
    const bars = `<div class="guesses">${e.top.map((t) => `<div class="guess ${t.sign === target ? "hit" : ""}"><span>${esc(pretty(t.sign))}</span><div class="meter"><div style="width:${Math.round(t.share * 100)}%"></div></div><b>${Math.round(t.share * 100)}%</b></div>`).join("")}</div>`;
    if (e.unsure) {
      result.innerHTML = resultHTML("", pretty(e.top[0].sign) + "?", "Not sure – please sign again",
        "The model was not confident enough to give an answer, so this try does not count. Sign a little slower, with your hands clearly in view. " + bars);
      return;
    }
    mark("words", target, rank === 0);
    const title = rank === 0 ? "Correct ✓" : rank > 0 ? `Close: your sign was guess #${rank + 1}` : "Not recognised as this sign";
    result.innerHTML = resultHTML(rank === 0 ? "good" : rank > 0 ? "" : "bad", pretty(e.top[0].sign), title,
      (rank === 0 ? "The model's top guess matches. " : "Check handshape, position and movement. ") + bars);
  }, (r) => {
    const w = r.word_state || {};
    $("#live-hint").textContent = w.capturing ? `Capturing your sign… ${w.frames} frames. Lower your hands to finish.`
      : (w.hands ? (w.raised ? "Hands raised" : "Hands resting: raise them to start a sign.") : "Raise your hands to start a sign.");
  });
}

const QUIZ_LEVELS = {
  1: { name: "Level 1 · Letters", desc: "10 letters from memory.", kinds: ["letter"] },
  2: { name: "Level 2 · Word signs", desc: "10 word signs from memory.", kinds: ["word"] },
  3: { name: "Level 3 · Mixed", desc: "Letters and word signs together.", kinds: ["letter", "word"] },
};
const QUIZ_TRIES = 3;          // attempts per question
const QUIZ_READY_S = 3;        // get-ready countdown before each question

function pageSpell(token) {
  const h = state.health;
  if (!h.letters.ready) return notReady("Letter");
  const known = new Set(h.letters.letters);
  const fallback = ["HELLO", "HELP", "YES", "NO", "GOOD", "NAME", "LOVE", "BOOK", "WATER", "FRIEND"];
  const pool = (h.words.ready ? h.words.signs : fallback).filter((w) => w.length >= 2 && w.length <= 9 && [...w].every((c) => known.has(c)));
  const words = pool.length ? pool : fallback;
  let word = "", pos = 0, mistakes = [], done = false;
  const slot = shell("Spell a word", "The app gives you a word. Fingerspell it letter by letter: each letter is checked. When the word is complete, you see its word sign.", `
    <div class="card target-card"><div class="label">Spell this word</div>
      <div class="word-target" id="spelled"></div>
      <p class="hint" id="spellhint"></p>
      <div class="row" style="justify-content:center"><button class="btn ghost" id="skipl">Show me this letter</button><button class="btn secondary" id="next">New word</button></div>
      <div class="example-box" id="ex" style="margin-top:10px"></div></div>
    <div class="card hidden" id="after"></div>`);
  const result = $("#result");
  const setEx = (html) => { $("#ex").innerHTML = html; $("#ex").style.display = html ? "" : "none"; };
  function render() {
    $("#spelled").innerHTML = [...word].map((c, i) => i < pos
      ? `<span style="color:var(--good, #1e8e5a)">${esc(c)}</span>`
      : i === pos && !done ? `<span style="text-decoration:underline">${esc(c)}</span>`
      : `<span style="opacity:.35">${esc(c)}</span>`).join("");
    $("#spellhint").textContent = done ? "Complete!" : `Letter ${pos + 1} of ${word.length}: sign ${word[pos]}`;
    $("#skipl").style.display = done ? "none" : "";
  }
  function newWord() {
    let w; do { w = pick(words); } while (words.length > 1 && w === word);
    word = w; pos = 0; mistakes = []; done = false;
    setEx(""); $("#after").classList.add("hidden");
    render(); resetCamera();
    result.innerHTML = resultHTML("", null, `Spell ${esc(pretty(word))}`, "Hold each letter steady, and lower your hand between letters (needed for double letters like LL).");
  }
  function finishWord() {
    done = true; render();
    const sign = h.words.ready && h.words.signs.includes(word) ? word : null;
    const slips = mistakes.length ? `<p class="hint">Letters to practise: ${[...new Set(mistakes.map((m) => m.want))].map((l) => `<a href="#/letters"><b>${esc(l)}</b></a>`).join(", ")} (${mistakes.map((m) => `${esc(m.want)} was read as ${esc(m.got)}`).join(", ")}).</p>` : `<p class="hint">No mistakes. Perfect spelling!</p>`;
    $("#after").innerHTML = `<div class="label">Well done</div>${slips}${sign ? `<div class="label" style="margin-top:12px">Now learn the word sign for ${esc(pretty(sign))}</div>${wordHow(sign)}<p></p><a class="btn" href="#/words?sign=${encodeURIComponent(sign)}">Practise this sign</a>` : ""}`;
    $("#after").classList.remove("hidden");
    result.innerHTML = resultHTML("good", null, `You spelled ${esc(pretty(word))} ✓`, mistakes.length ? `${mistakes.length} slip(s) on the way.` : "First try on every letter!");
  }
  $("#next").onclick = newWord;
  $("#skipl").onclick = () => { if (!done) setEx(letterImg(word[pos])); };
  newWord();
  useCamera(slot, "letters", (e) => {
    if (token !== state.token || e.kind !== "letter" || done) return;
    const want = word[pos];
    if (e.letter === want) {
      pos += 1; setEx("");
      if (pos >= word.length) return finishWord();
      render();
      result.innerHTML = resultHTML("good", e.letter, `${esc(e.letter)} ✓`, `Next: ${esc(word[pos])}${word[pos] === want ? " (same letter again: lower your hand first)" : ""}`);
    } else {
      mistakes.push({ want, got: e.letter });
      setEx(letterImg(want));
      result.innerHTML = resultHTML("bad", e.letter, `That was ${esc(e.letter)}, not ${esc(want)}`, `Compare with the example picture for ${esc(want)}, lower your hand, and try again.`);
    }
  }, (r) => { $("#live-hint").textContent = r.hand && r.leading ? `Reading: ${r.leading} (${Math.round(r.agreement * 100)}% of 11 frames, needs 80%)` : "Show one hand inside the frame."; });
}

function pageQuiz(token) {
  const h = state.health;
  const avail = (k) => k === "letter" ? h.letters.ready : h.words.ready;
  const level = Number((location.hash.split("?")[1] || "").replace("level=", "")) || 0;
  if (!QUIZ_LEVELS[level]) {
    view.innerHTML = `<div class="page-head"><div><h1>Test yourself</h1><p class="lead">Pick a level. Each question gives you a short get-ready countdown and ${QUIZ_TRIES} tries.</p></div></div>
      <div class="level-grid">${Object.entries(QUIZ_LEVELS).map(([n, L]) => {
        const ok = L.kinds.every(avail);
        return `<a class="card level-card" ${ok ? `href="#/quiz?level=${n}"` : ""} style="${ok ? "" : "opacity:.5"}"><span class="num">Level ${n}</span><h2>${L.name.split(" · ")[1]}</h2><p>${L.desc}${ok ? "" : " (not available)"}</p></a>`;
      }).join("")}</div>`;
    return;
  }
  const L = QUIZ_LEVELS[level];
  if (!L.kinds.every(avail)) return notReady("Letter or word-sign");
  const pool = [...(L.kinds.includes("letter") ? h.letters.letters.map((x) => ({ kind: "letter", item: x })) : []),
                ...(L.kinds.includes("word") ? h.words.signs.slice(0, 60).map((x) => ({ kind: "word", item: x })) : [])];
  const N = 10, qs = [];
  while (qs.length < N) { const q = pick(pool); if (!qs.length || qs[qs.length - 1].item !== q.item || pool.length < 2) qs.push(q); }
  const answers = [];
  let i = 0, tries = 0, reads = [], live = false;
  const slot = shell(L.name, `No examples. Sign each prompt from memory. You get ${QUIZ_TRIES} tries per question.`, `<div class="card target-card" id="qcard"></div>`);
  const result = $("#result");
  const dots = () => `<div class="progress-dots">${qs.map((_, k) => `<span class="${k < answers.length ? (answers[k].ok ? "ok" : "no") : k === i ? "cur" : ""}"></span>`).join("")}</div>`;
  function card(extra) {
    const q = qs[i];
    $("#qcard").innerHTML = `${dots()}<div class="label">Question ${i + 1} of ${N} · ${q.kind === "letter" ? "letter" : "word sign"}</div>
      <div class="${q.kind === "letter" ? "target-letter" : "word-target"}">${esc(pretty(q.item))}</div>
      <p class="hint">Try ${Math.min(tries + 1, QUIZ_TRIES)} of ${QUIZ_TRIES}</p>${extra || ""}
      <div class="row" style="justify-content:center"><button class="btn ghost" id="skip">Skip</button></div>`;
    $("#skip").onclick = () => finishQuestion(false);
  }
  async function show() {
    const q = qs[i]; tries = 0; reads = []; live = false;
    setMode(q.kind === "letter" ? "letters" : "words");
    for (let c = QUIZ_READY_S; c > 0; c--) {
      if (token !== state.token) return;
      card(); result.innerHTML = resultHTML("", null, `Get ready… ${c}`, q.kind === "letter" ? "Lower your hand, then hold the handshape when it says Go." : "Keep your hands down until it says Go.");
      await sleep(1000);
    }
    if (token !== state.token) return;
    resetCamera();          // drop anything captured during the countdown
    live = true; card();
    result.innerHTML = resultHTML("", null, "Go!", q.kind === "letter" ? "Hold the handshape steady." : "Raise your hands, sign, then lower them.");
  }
  async function attempt(read) {
    if (!live) return;
    const q = qs[i]; tries += 1; reads.push(read);
    if (read === q.item) return finishQuestion(true);
    if (tries >= QUIZ_TRIES) return finishQuestion(false);
    live = false; card();
    result.innerHTML = resultHTML("bad", pretty(read), `Not quite. ${QUIZ_TRIES - tries} ${QUIZ_TRIES - tries === 1 ? "try" : "tries"} left`,
      q.kind === "letter" ? "Lower your hand briefly, then sign again." : "Lower your hands, then sign again.");
    await sleep(1200);
    if (token !== state.token) return;
    resetCamera(); live = true;
  }
  function finishQuestion(ok) {
    live = false;
    const q = qs[i];
    answers.push({ ...q, ok, tries: ok ? tries : tries || 0, reads: reads.slice() });
    mark(q.kind === "letter" ? "letters" : "words", q.item, ok);
    result.innerHTML = ok ? resultHTML("good", pretty(q.item), "Correct ✓", tries > 1 ? `Got it on try ${tries}.` : "First try!")
      : resultHTML("bad", reads.length ? pretty(reads[reads.length - 1]) : null, reads.length ? "Out of tries" : "Skipped", `Answer: <b>${esc(pretty(q.item))}</b>`);
    i += 1;
    setTimeout(() => { if (token !== state.token) return; i < N ? show() : finish(); }, 1500);
  }
  function finish() {
    const score = answers.filter((a) => a.ok).length;
    const first = answers.filter((a) => a.ok && a.tries === 1).length;
    $("#qcard").innerHTML = `${dots()}<div class="label">Your score</div><div class="score">${score} / ${N}</div>
      <p class="hint">${first} correct on the first try</p>
      <table><tr><th>Prompt</th><th>Model read</th><th>Tries</th><th></th></tr>${answers.map((a) => `<tr><td><b>${esc(pretty(a.item))}</b></td><td>${esc(a.reads.length ? a.reads.map(pretty).join(", ") : "skipped")}</td><td>${a.reads.length}</td><td>${a.ok ? "✓" : "✗"}</td></tr>`).join("")}</table>
      <div class="row" style="justify-content:center;margin-top:14px"><button class="btn" id="again">Try again</button><a class="btn secondary" href="#/quiz">Other level</a></div>`;
    $("#again").onclick = () => route();
    result.innerHTML = "";
  }
  card();
  useCamera(slot, qs[0].kind === "letter" ? "letters" : "words", (e) => {
    if (token !== state.token || !live) return;
    const q = qs[i];
    if (q.kind === "letter" && e.kind === "letter") attempt(e.letter);
    if (q.kind === "word" && e.kind === "word") {
      if (e.unsure && e.top[0].sign !== q.item) {   // not confident: ask again, no try used
        result.innerHTML = resultHTML("", pretty(e.top[0].sign) + "?", "Not sure – sign again", "The model was not confident, so this does not use a try.");
        return;
      }
      attempt(e.top[0].sign);
    }
  });
  show();
}

function pageAbout() {
  const h = state.health, pct = (v) => v == null ? "–" : `${Math.round(v * 100)}%`;
  view.innerHTML = `
    <div class="page-head"><div><h1>About SignPath</h1><p class="lead">A student project by SriHarsha Rao Ramaraju and Ayush Rathod.</p></div></div>
    <div class="setup-grid">
      <div class="card"><h2>Letters</h2><p>MediaPipe finds 21 points on your hand. A nearest-neighbour model compares them with ${h.letters.ready ? h.letters.samples.toLocaleString() : "the"} hands measured from the Kaggle Alphabet dataset, and 9 of 11 frames must agree.</p>
        ${h.letters.ready ? `<p class="hint">Accuracy on held-out dataset photos: ${pct(h.letters.test_accuracy)}. Expect less on a webcam.</p>` : ""}</div>
      <div class="card"><h2>Word signs</h2><p>The movement of both hands, measured from your shoulders, is compared with ${h.words.ready ? h.words.signs.length : "the"} signs learned from the Microsoft Citizen dataset.</p>
        ${h.words.ready && h.words.test_accuracy != null ? `<p class="hint">Accuracy on signers the model had not seen: ${pct(h.words.test_accuracy)}, or ${pct(h.words.test_top3)} counting its top 3 guesses.</p>` : ""}</div>
      <div class="card"><h2>Your privacy</h2><p>The camera picture is read inside your browser and is never uploaded or saved. Your progress is stored only in this browser.</p></div>
      <div class="card"><h2>Good to know</h2><p>SignPath is a non-commercial learning prototype and makes mistakes. It works best in good light, with your shoulders and hands in view.</p>
        <p><a href="https://github.com/ayushrathod03/Signpath">See the code on GitHub</a></p></div>
    </div>`;
}

/* ---------- router ---------- */
const ROUTES = { "/": pageHome, "/letters": pageLetters, "/words": pageWords, "/quiz": pageQuiz, "/spell": pageSpell, "/about": pageAbout };
const CAMERA_PAGES = new Set(["/letters", "/words", "/quiz", "/spell"]);
function route() {
  const path = location.hash.replace(/^#/, "").split("?")[0] || "/";
  state.token += 1; state.onEvent = null; state.onState = null;
  document.body.appendChild(cameraPanel); cameraPanel.classList.add("hidden"); $("#live-hint").textContent = "";
  if (!CAMERA_PAGES.has(path) || !(path === "/letters" ? state.health.letters.ready : path === "/words" ? state.health.words.ready : true)) stopCamera();
  document.querySelectorAll(".topbar nav a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + path));
  (ROUTES[path] || pageHome)(state.token);
  window.scrollTo(0, 0);
}
async function init() {
  view.innerHTML = '<div class="card">Loading SignPath…</div>';
  state.models = await loadModels(new URL("./models/", import.meta.url));
  const { letters, words } = state.models;
  state.health = {
    letters: letters.model ? { ready: true, letters: letters.model.info.classes, ...pickInfo(letters.model.info) } : { ready: false, letters: [] },
    words: words.model ? { ready: true, signs: words.model.info.signs, ...pickInfo(words.model.info) } : { ready: false, signs: [] },
  };
  state.camera = new Camera($("#video"), state.models, handle);
  $("#retry").onclick = () => state.camera.start();
  window.addEventListener("hashchange", route);
  route();
}
const pickInfo = ({ samples, test_accuracy, test_top3 }) => ({ samples, test_accuracy, test_top3 });
init();
