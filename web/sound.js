// 牌桌音效。不带任何音频文件：每个声音都是用 Web Audio 现场合成的（几段噪声和正弦波），
// 所以没有版权问题，也不用多下载东西。以后想换成真的录音，只要把 SOUNDS 里对应的函数换成播放文件。
//
// 每个声音是一个函数 (ctx, out, t)：在 ctx 的时间 t 开始，往 out 上接节点。
// 这样同一份代码既能实时播放，也能交给 OfflineAudioContext 渲染出来检查（见 render）。

const rand = (lo, hi) => lo + Math.random() * (hi - lo);

/** 一个音：从 freq 滑到 to，音量很快起来再指数衰减。 */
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

/** 一段过了滤波器的噪声：纸牌、筹码的“沙”声都靠它。 */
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

/** 一枚筹码落下：很短的一声脆响。 */
function chip(ctx, out, t, gain = 0.3) {
  tone(ctx, out, t, { freq: rand(2300, 3300), to: rand(1500, 1900), type: 'triangle', dur: 0.045, gain });
  noise(ctx, out, t, { dur: 0.03, gain: gain * 0.6, freq: 4500 });
}

/** 一摞筹码：n 枚，间隔略有参差。 */
function chips(ctx, out, t, n, gap = 0.05, gain = 0.3) {
  let at = t;
  for (let i = 0; i < n; i += 1) {
    chip(ctx, out, at, gain * rand(0.7, 1));
    at += gap * rand(0.6, 1.3);
  }
}

/** 一张牌滑出来 / 翻开。 */
function card(ctx, out, t, gain = 0.5) {
  noise(ctx, out, t, { dur: 0.07, gain, type: 'bandpass', freq: 3200, to: 1800, q: 0.9 });
}

export const SOUNDS = {
  // 发牌：两张牌滑到你面前
  deal(ctx, out, t) { card(ctx, out, t); card(ctx, out, t + 0.11); },
  // 翻公共牌
  flop(ctx, out, t) { for (let i = 0; i < 3; i += 1) card(ctx, out, t + i * 0.09, 0.55); },
  turn(ctx, out, t) { card(ctx, out, t, 0.6); },
  // 下盲注：一枚筹码
  blind(ctx, out, t) { chip(ctx, out, t, 0.22); },
  // 过牌：敲两下桌子
  check(ctx, out, t) {
    for (const at of [0, 0.13]) {
      tone(ctx, out, t + at, { freq: 150, to: 75, dur: 0.08, gain: 0.32 });
      noise(ctx, out, t + at, { dur: 0.025, gain: 0.12, type: 'lowpass', freq: 900 });
    }
  },
  // 跟注：几枚筹码推出去
  call(ctx, out, t) { chips(ctx, out, t, 3); },
  // 下注 / 加注：一摞筹码，比跟注多，最后重重落一下
  raise(ctx, out, t) {
    chips(ctx, out, t, 6, 0.042, 0.34);
    tone(ctx, out, t + 0.3, { freq: 420, to: 640, type: 'triangle', dur: 0.12, gain: 0.16 });
  },
  // 弃牌：牌扔回去，一声低而软的“唰”
  fold(ctx, out, t) {
    noise(ctx, out, t, { dur: 0.22, gain: 0.75, type: 'bandpass', freq: 1300, to: 380, q: 0.8 });
  },
  // 全下：所有筹码哗地推出去，底下垫一声闷响
  allin(ctx, out, t) {
    tone(ctx, out, t, { freq: 95, to: 42, dur: 0.5, gain: 0.5 });
    chips(ctx, out, t + 0.03, 12, 0.04, 0.36);
    tone(ctx, out, t + 0.5, { freq: 523, to: 784, type: 'triangle', dur: 0.2, gain: 0.12 });
  },
  // 轮到你了：轻轻一声
  yourturn(ctx, out, t) {
    tone(ctx, out, t, { freq: 880, dur: 0.14, gain: 0.2 });
    tone(ctx, out, t + 0.09, { freq: 1175, dur: 0.18, gain: 0.17 });
  },
  // 摊牌：翻开底牌
  showdown(ctx, out, t) { card(ctx, out, t, 0.6); card(ctx, out, t + 0.08, 0.6); },
  // 你赢了：收筹码，加一小段上行的音
  win(ctx, out, t) {
    chips(ctx, out, t, 7, 0.05, 0.26);
    [523, 659, 784, 1047].forEach((freq, i) => {
      tone(ctx, out, t + 0.05 + i * 0.09, { freq, type: 'triangle', dur: 0.22, gain: 0.2 });
    });
  },
  // 别人赢了：只有筹码被收走的声音
  lose(ctx, out, t) { chips(ctx, out, t, 5, 0.06, 0.2); },
  // 再买入：一摞新筹码放上桌
  rebuy(ctx, out, t) { chips(ctx, out, t, 5, 0.035, 0.28); },
};

let ctx = null;
let master = null;
let enabled = localStorage.getItem('poker.sound') !== 'off';

/** 浏览器要求先有一次点击才能出声：第一次播放时再建 AudioContext（那时你已经点过“开始”了）。 */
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
    } catch (err) { // 出不了声不该影响打牌
      console.warn('音效播放失败', err);
    }
  },
  /** 离线渲染一个声音，返回采样（检查“确实有声、没有爆音”用）。 */
  async render(name, seconds = 1.2) {
    const off = new OfflineAudioContext(1, Math.ceil(44100 * seconds), 44100);
    const out = off.createGain();
    out.gain.value = 0.55;
    out.connect(off.destination);
    SOUNDS[name](off, out, 0.01);
    return (await off.startRendering()).getChannelData(0);
  },
};
