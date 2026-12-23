// Table sound effects. No audio files: every sound is synthesised on the spot with Web Audio (a few bursts
// of noise and sine waves), so there are no copyright issues and nothing extra to download. To switch to
// real recordings later, just replace the matching function in SOUNDS with one that plays a file.
//
// Each sound is a function (ctx, out, t): it starts at time t of ctx and connects its nodes to out.
// That way the same code can play live and can also be rendered by an OfflineAudioContext for checking (see render).

const rand = (lo, hi) => lo + Math.random() * (hi - lo);

/** One tone: glides from freq to to; the volume rises fast, then decays exponentially. */
function tone(ctx, out, t, { freq, to = freq, type = 'sine', dur = 0.1, gain = 0.2 }) {
  const osc = ctx.createOscillator();
  const amp = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, t);
  osc.frequency.exponentialRampToValueAtTime(to, t + dur);
  amp.gain.setValueAtTime(0.0001, t);
  amp.gain.exponentialRampToValueAtTime(gain, t + 0.004);
  amp.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  osc.connect(amp).connect(out);
  osc.start(t);
  osc.stop(t + dur + 0.02);
}

/** A burst of filtered noise: the rustle of cards and chips comes from this. */
function noise(ctx, out, t, { dur = 0.08, gain = 0.2, type = 'highpass', freq = 2000, to = freq, q = 0.7 }) {
  const frames = Math.ceil(ctx.sampleRate * dur);
  const buffer = ctx.createBuffer(1, frames, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < frames; i += 1) data[i] = Math.random() * 2 - 1;
  const src = ctx.createBufferSource();
  const filter = ctx.createBiquadFilter();
  const amp = ctx.createGain();
  src.buffer = buffer;
  filter.type = type;
  filter.Q.value = q;
  filter.frequency.setValueAtTime(freq, t);
  filter.frequency.exponentialRampToValueAtTime(to, t + dur);
  amp.gain.setValueAtTime(gain, t);
  amp.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(filter).connect(amp).connect(out);
  src.start(t);
}

/** One chip landing: a very short, crisp click. */
function chip(ctx, out, t, gain = 0.3) {
  tone(ctx, out, t, { freq: rand(2300, 3300), to: rand(1500, 1900), type: 'triangle', dur: 0.045, gain });
  noise(ctx, out, t, { dur: 0.03, gain: gain * 0.6, freq: 4500 });
}

/** A stack of chips: n of them, with slightly uneven gaps. */
function chips(ctx, out, t, n, gap = 0.05, gain = 0.3) {
  let at = t;
  for (let i = 0; i < n; i += 1) {
    chip(ctx, out, at, gain * rand(0.7, 1));
    at += gap * rand(0.6, 1.3);
  }
}

/** One card sliding out / being turned over. */
function card(ctx, out, t, gain = 0.5) {
  noise(ctx, out, t, { dur: 0.07, gain, type: 'bandpass', freq: 3200, to: 1800, q: 0.9 });
}

export const SOUNDS = {
  // deal: two cards slide in front of you
  deal(ctx, out, t) { card(ctx, out, t); card(ctx, out, t + 0.11); },
  // turning over board cards
  flop(ctx, out, t) { for (let i = 0; i < 3; i += 1) card(ctx, out, t + i * 0.09, 0.55); },
  turn(ctx, out, t) { card(ctx, out, t, 0.6); },
  // posting a blind: one chip
  blind(ctx, out, t) { chip(ctx, out, t, 0.22); },
  // check: two knocks on the table
  check(ctx, out, t) {
    for (const at of [0, 0.13]) {
      tone(ctx, out, t + at, { freq: 150, to: 75, dur: 0.08, gain: 0.32 });
      noise(ctx, out, t + at, { dur: 0.025, gain: 0.12, type: 'lowpass', freq: 900 });
    }
  },
  // call: a few chips pushed forward
  call(ctx, out, t) { chips(ctx, out, t, 3); },
  // bet / raise: a stack of chips, more than a call, ending with a heavy thump
  raise(ctx, out, t) {
    chips(ctx, out, t, 6, 0.042, 0.34);
    tone(ctx, out, t + 0.3, { freq: 420, to: 640, type: 'triangle', dur: 0.12, gain: 0.16 });
  },
  // fold: cards tossed back, a low, soft swish
  fold(ctx, out, t) {
    noise(ctx, out, t, { dur: 0.22, gain: 0.75, type: 'bandpass', freq: 1300, to: 380, q: 0.8 });
  },
  // all-in: every chip shoved forward with a rush, over a dull thud
  allin(ctx, out, t) {
    tone(ctx, out, t, { freq: 95, to: 42, dur: 0.5, gain: 0.5 });
    chips(ctx, out, t + 0.03, 12, 0.04, 0.36);
    tone(ctx, out, t + 0.5, { freq: 523, to: 784, type: 'triangle', dur: 0.2, gain: 0.12 });
  },
  // your turn: a gentle chime
  yourturn(ctx, out, t) {
    tone(ctx, out, t, { freq: 880, dur: 0.14, gain: 0.2 });
    tone(ctx, out, t + 0.09, { freq: 1175, dur: 0.18, gain: 0.17 });
  },
  // showdown: hole cards turned over
  showdown(ctx, out, t) { card(ctx, out, t, 0.6); card(ctx, out, t + 0.08, 0.6); },
  // you won: chips collected, plus a short rising run of notes
  win(ctx, out, t) {
    chips(ctx, out, t, 7, 0.05, 0.26);
    [523, 659, 784, 1047].forEach((freq, i) => {
      tone(ctx, out, t + 0.05 + i * 0.09, { freq, type: 'triangle', dur: 0.22, gain: 0.2 });
    });
  },
  // someone else won: only the sound of chips being taken away
  lose(ctx, out, t) { chips(ctx, out, t, 5, 0.06, 0.2); },
  // rebuy: a fresh stack of chips set on the table
  rebuy(ctx, out, t) { chips(ctx, out, t, 5, 0.035, 0.28); },
};

let ctx = null;
let master = null;
let enabled = localStorage.getItem('poker.sound') !== 'off';

/** Browsers need a click before any sound: the AudioContext is created on the first play (by then you have clicked "Start"). */
function live() {
  if (!ctx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    ctx = new AC();
    master = ctx.createGain();
    master.gain.value = 0.55;
    master.connect(ctx.destination);
  }
  if (ctx.state === 'suspended') ctx.resume();
  return ctx;
}

export const sound = {
  get on() { return enabled; },
  set on(value) {
    enabled = Boolean(value);
    localStorage.setItem('poker.sound', enabled ? 'on' : 'off');
  },
  play(name) {
    if (!enabled || !SOUNDS[name]) return;
    try {
      const c = live();
      if (c) SOUNDS[name](c, master, c.currentTime + 0.01);
    } catch (err) { // a failed sound should not get in the way of the game
      console.warn('Sound playback failed', err);
    }
  },
  /** Render one sound offline and return the samples (to check "there really is sound, and no clipping"). */
  async render(name, seconds = 1.2) {
    const off = new OfflineAudioContext(1, Math.ceil(44100 * seconds), 44100);
    const out = off.createGain();
    out.gain.value = 0.55;
    out.connect(off.destination);
    SOUNDS[name](off, out, 0.01);
    return (await off.startRendering()).getChannelData(0);
  },
};

// ---- voice callouts ----
// The browser's own speech synthesis says the action out loud ("Call", "Raise" ...). No audio files here either.
// It is off by default: the voice differs from browser to browser, so you turn it on in Settings.

let speaking = localStorage.getItem('poker.voice') === 'on';
let picked; // the English voice, chosen once the browser has loaded its list

/** Prefer a local en-US voice, then any English one; undefined lets the browser use its default. */
function englishVoice() {
  if (picked) return picked;
  const all = window.speechSynthesis.getVoices();
  picked = all.find((v) => v.lang === 'en-US' && v.localService)
    || all.find((v) => v.lang === 'en-US')
    || all.find((v) => v.lang.startsWith('en'));
  return picked;
}

export const voice = {
  supported: typeof window !== 'undefined' && 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window,
  get on() { return speaking && voice.supported; },
  set on(value) {
    speaking = Boolean(value);
    localStorage.setItem('poker.voice', speaking ? 'on' : 'off');
    if (!speaking && voice.supported) window.speechSynthesis.cancel();
  },
  /** Say one short phrase. A new phrase cuts off the previous one, so the voice never falls behind the table. */
  say(text) {
    if (!text || !voice.on) return;
    try {
      const line = new SpeechSynthesisUtterance(text);
      const v = englishVoice();
      if (v) line.voice = v;
      line.lang = 'en-US';
      line.rate = 1.1;
      line.volume = 0.9;
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(line);
    } catch (err) { // a failed callout should not get in the way of the game
      console.warn('Voice callout failed', err);
    }
  },
};
