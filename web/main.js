// 德州扑克网页端。规则、机器人、提示全在 Pyodide 里跑的同一份 Python（holdem），
// 这里只做三件事：把 holdem.webapi.Session 返回的 JSON 画出来、按节奏播放事件、把你的点击变成动作。
// 页面自己不算筹码、不判断输赢：每个事件都带着“这件事发生之后的牌桌”，照着画就行。

import { sound } from './sound.js';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const SUITS = { s: '♠', h: '♥', d: '♦', c: '♣' };
const HUMAN = 0;

// ---- 启动 Pyodide，装载 holdem ----

let session;
try {
  $('loading-text').textContent = '正在加载 Python 运行时…';
  const zipPromise = fetch('holdem.zip').then((r) => r.arrayBuffer()); // 和运行时同时下载
  const pyodide = await loadPyodide();
  $('loading-text').textContent = '正在装载牌局代码…';
  pyodide.unpackArchive(await zipPromise, 'zip');
  session = pyodide.pyimport('holdem.webapi').Session();
} catch (err) {
  $('loading').classList.add('failed');
  $('loading-text').textContent = `加载失败：${err}`;
  throw err;
}

/** 调 Session 的一个方法。参数和返回值都是 JSON；做不了的请求返回 {ok: false, error}。 */
function call(method, ...args) {
  try {
    const text = session[method](...args.map((a) => (typeof a === 'object' ? JSON.stringify(a) : a)));
    return JSON.parse(text);
  } catch (err) { // Python 那边真的出了异常（不该发生）：留在控制台里，页面上说一声
    console.error(err);
    return { ok: false, error: `程序出错了：${String(err).trim().split('\n').pop()}` };
  }
}

// ---- 页面上的状态 ----

const DELAY = { think: 700, rebuy: 450, blind: 250, street: 650, refund: 450, showdown: 700, win: 650 }; // 毫秒
const NEXT_DELAY = { fold: 2400, showdown: 4200 }; // 一手打完到自动发下一手：摊牌的要多留点时间看牌
let speed = Number(localStorage.getItem('poker.speed')) || 1; // 停顿的倍数，越小越快
let config = null;     // 这一局的开局设置：{bots, stack, sb, bb, rebuy}
let ended = false;     // 点了“结束”：牌桌留着看，但不能再行动
let S = null;          // 最近一次回复：座位、你的底牌、能做的动作、结果……
let T = null;          // 现在画在桌上的牌桌（筹码、本轮投入、底池、公共牌）
let view = {};         // 只和显示有关的东西：谁在想、谁刚说了什么、亮了什么牌
let playing = 0;       // 每开一局加一：旧的一局里还在等的停顿醒来后发现对不上就自己退出

const pause = (kind) => sleep(DELAY[kind] * speed);

function resetView() {
  view = { acting: null, said: {}, shown: {}, won: {}, fresh: [], banner: [], settled: false };
}

// ---- 画 ----

function cardHtml(code, cls = '') {
  if (!code) return `<span class="card back ${cls}"></span>`;
  const rank = code[0] === 'T' ? '10' : code[0];
  const red = code[1] === 'h' || code[1] === 'd' ? 'red' : '';
  return `<span class="card ${red} ${cls}"><b>${rank}</b><i>${SUITS[code[1]]}</i></span>`;
}

function seatCards(i) {
  const seat = S.seats[i];
  if (seat.out) return '';
  if (i === HUMAN) return S.hole.map((c) => cardHtml(c, 'big')).join('');
  if (view.shown[i]) return view.shown[i].cards.map((c) => cardHtml(c)).join('');
  if (!T.in_hand[i]) return '';
  return cardHtml(null, 'small') + cardHtml(null, 'small');
}

function renderSeats() {
  const n = S.seats.length;
  const html = S.seats.map((seat, i) => {
    // 你在正下方，其余的人顺时针排开（行动顺序也是顺时针）
    // 这里只给方向（单位圆上的一个点），离桌子中心多远由样式表按屏幕宽窄决定
    const angle = Math.PI / 2 + (i * 2 * Math.PI) / n;
    const at = `--cx:${Math.cos(angle).toFixed(4)};--cy:${Math.sin(angle).toFixed(4)}`;
    const folded = !seat.out && !T.in_hand[i];
    const allin = T.in_hand[i] && T.stacks[i] === 0 && !view.settled;
    const cls = ['seat', i === HUMAN ? 'me' : '', seat.out ? 'out' : '', folded ? 'folded' : '',
      view.acting === i ? 'acting' : '', view.won[i] ? 'winner' : ''].join(' ');
    const tags = [];
    if (!seat.out) {
      if (i === S.button) tags.push('<span class="tag dealer">庄</span>');
      if (i === S.sb_seat) tags.push('<span class="tag">小盲</span>');
      if (i === S.bb_seat) tags.push('<span class="tag">大盲</span>');
    }
    let said = view.said[i] || '';
    if (seat.out) said = '出局';
    else if (view.shown[i]) said = view.shown[i].made;
    else if (folded) said = '弃牌';
    else if (allin && !said) said = '全下';
    // 分钱时先显示从池里拿到多少；这手牌结清以后换成每个人的净输赢
    let delta = '';
    const net = view.settled ? S.result.deltas[i] : 0;
    if (net) delta = `<span class="delta ${net > 0 ? 'up' : 'down'}">${net > 0 ? '+' : '−'}${Math.abs(net)}</span>`;
    else if (view.won[i]) delta = `<span class="delta up">+${view.won[i]}</span>`;
    const style = seat.style ? `<span>${seat.style}</span>` : '';
    let bet = '';
    if (T.bets[i] > 0) bet = `<div class="bet" style="${at}">${T.bets[i]}</div>`;
    return `<div class="${cls}" style="${at}">
      <div class="cards">${seatCards(i)}</div>
      <div class="plate">
        <div class="tags">${tags.join('')}</div>
        <div class="name">${seat.name}${style}</div>
        <div class="stack">${T.stacks[i]}${delta}</div>
      </div>
      <div class="said">${said}</div>
    </div>${bet}`;
  });
  $('seats').innerHTML = html.join('');
}

function renderBoard() {
  const cards = [];
  for (let k = 0; k < 5; k += 1) {
    const code = T.board[k];
    cards.push(code ? cardHtml(code, view.fresh.includes(code) ? 'new' : '') : '<span class="card slot"></span>');
  }
  $('board').innerHTML = cards.join('');
  $('pot').innerHTML = `底池 <b>${T.pot}</b>`;
  $('banner').innerHTML = view.banner.map((line) => `<div>${line}</div>`).join('');
}

function render() {
  if (!S) return;
  // 随机抽的对手，风格要到这一局结束才知道
  const styles = S.seats.slice(1).map((seat) => seat.style);
  const rivals = styles.every(Boolean) ? styles.join('、') : `${styles.length} 个对手`;
  $('meta').textContent = `第 ${S.hand_no} 手 · 盲注 ${S.sb}/${S.bb} · 你 对 ${rivals}`;
  renderSeats();
  renderBoard();
  view.fresh = [];
}

function setStatus(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}

// ---- 你的操作 ----

function showActions() {
  const lg = S.legal;
  $('btn-next').hidden = true;
  $('actions').hidden = false;
  $('btn-fold').hidden = !lg.fold;
  $('btn-call').innerHTML = `${lg.check ? '过牌' : `跟注 ${lg.call}${lg.call_allin ? '（全下）' : ''}`}<kbd>C</kbd>`;
  const canRaise = lg.raise_max > 0;
  $('raise').hidden = !canRaise;
  $('btn-raise').hidden = !canRaise;
  if (canRaise) {
    const fixed = lg.raise_min === lg.raise_max; // 只够全下：不用选数额
    $('raise-range').hidden = fixed;
    $('raise-num').hidden = fixed;
    for (const input of [$('raise-range'), $('raise-num')]) {
      input.min = lg.raise_min;
      input.max = lg.raise_max;
      input.step = 1;
    }
    $('presets').innerHTML = (fixed ? [] : lg.presets)
      .map((p) => `<button type="button" class="btn small" data-to="${p.to}" data-key="${p.key}">${p.label}</button>`).join('');
    const start = lg.presets.find((p) => p.key === 'half') || lg.presets[0];
    setRaise(start.to);
  }
  setStatus('轮到你了');
  sound.play('yourturn');
  setTimeout(showHint, 0); // 先让按钮出来，再算提示（要模拟几千局）
}

function setRaise(value) {
  const lg = S.legal;
  const to = Math.max(lg.raise_min, Math.min(lg.raise_max, Math.round(Number(value) || 0)));
  $('raise-range').value = to;
  $('raise-num').value = to;
  const word = to === lg.raise_max ? '全下' : lg.opening ? '下注' : '加注到';
  $('btn-raise').innerHTML = `${word} ${to}<kbd>R</kbd>`;
  $('btn-raise').dataset.to = to;
}

function hideActions() {
  $('actions').hidden = true;
  $('btn-next').hidden = true;
  $('btn-next').classList.remove('auto');
  $('over').hidden = true;
  setStatus(''); // “轮到你了”不能留到别人行动的时候
  clearHint();
}

function act(action) {
  if (!S || ended || S.waiting !== 'you') return;
  const reply = call('act', action);
  if (!reply.ok) {
    setStatus(reply.error, true); // 引擎给的中文原因，按钮留着让你重选
    return;
  }
  hideActions();
  show(reply);
}

$('btn-fold').addEventListener('click', () => act({ kind: 'fold' }));
$('btn-call').addEventListener('click', () => act({ kind: S.legal.check ? 'check' : 'call' }));
$('btn-raise').addEventListener('click', () => act({ kind: 'raise', amount: Number($('btn-raise').dataset.to) }));
$('raise-range').addEventListener('input', (e) => setRaise(e.target.value));
$('raise-num').addEventListener('change', (e) => setRaise(e.target.value));
$('raise-num').addEventListener('keydown', (e) => {
  if (e.key !== 'Enter') return;
  setRaise(e.target.value); // 输完数字直接回车
  $('btn-raise').click();
});
$('presets').addEventListener('click', (e) => {
  const button = e.target.closest('button[data-to]');
  if (button) setRaise(button.dataset.to);
});
function goNext() {
  if (!S || ended || S.waiting !== 'next_hand') return;
  hideActions();
  show(call('next_hand'));
}

$('btn-next').addEventListener('click', goNext);

// ---- 自动发下一手 ----

let autoNext = localStorage.getItem('poker.auto') !== 'off';
let nextTicket = 0; // 每安排一次加一：旧的等待醒来后发现对不上就不发牌

/** 一手打完后等一小会儿自动发下一手；等的时候按钮上有一条进度，点它或按空格可以马上发。 */
async function scheduleNext() {
  const button = $('btn-next');
  button.classList.remove('auto');
  nextTicket += 1;
  // 你输光了要先决定买不买，这时不自动往下走
  if (!autoNext || !S || ended || S.waiting !== 'next_hand' || S.busted) return;
  const reply = S;
  const ticket = nextTicket;
  const wait = (reply.result.showdown ? NEXT_DELAY.showdown : NEXT_DELAY.fold) * speed;
  button.style.setProperty('--wait', `${wait}ms`);
  void button.offsetWidth; // 让进度条的动画从头开始
  button.classList.add('auto');
  await sleep(wait);
  if (ticket !== nextTicket || S !== reply || !autoNext) return;
  goNext();
}

// ---- 提示 ----

let hintOn = localStorage.getItem('poker.hint') !== 'off';
const pct = (x) => `${Math.round(x * 100)}%`;

function clearHint() {
  $('btn-hint').textContent = hintOn ? '关掉' : '打开';
  $('btn-hint').setAttribute('aria-pressed', String(hintOn));
  $('hint').innerHTML = `<p class="muted">${hintOn ? '轮到你的时候，这里显示赔率、胜率和建议。' : '提示已关闭。'}</p>`;
}

function showHint() {
  if (!hintOn || !S || S.waiting !== 'you' || $('actions').hidden) return;
  const reply = call('hint');
  if (!reply.ok) return;
  const h = reply.hint;
  const facts = [];
  if (h.to_call) {
    facts.push(['底池赔率', `${h.ratio.toFixed(1)} : 1 <small>底池 ${h.pot}，要跟 ${h.to_call}</small>`]);
    facts.push(['至少需要', `${pct(h.need)} <small>胜率到这个数跟注才不亏</small>`]);
  } else {
    facts.push(['底池', `${h.pot} <small>没人下注，可以免费过牌</small>`]);
  }
  facts.push(['估算胜率', pct(h.equity)]);
  if (h.to_call) facts.push(['跟注期望', `${h.ev_call >= 0 ? '+' : '−'}${Math.abs(h.ev_call).toFixed(1)} <small>筹码，和弃牌比</small>`]);
  facts.push(['现在的牌', h.made]);
  if (h.outs.length) {
    const groups = h.outs.map((o) => `${o.name} ${o.count} 张`).join('、');
    facts.push(['下一张', `${groups} <small>能改进，概率 ${pct(h.outs_chance)}</small>`]);
  }
  const short = h.to_call > 0 && h.equity < h.need;
  const need = h.to_call ? `<div class="need" style="left:${h.need * 100}%" data-label="至少 ${pct(h.need)}"></div>` : '';
  $('hint').innerHTML = `
    <p class="advice"><b>${h.advice}</b><span>${h.reason}</span></p>
    <div class="meter" title="估算胜率 ${pct(h.equity)}">
      <div class="fill ${short ? 'short' : ''}" style="width:${h.equity * 100}%"></div>${need}
    </div>
    <dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>
    <p class="hint-note">胜率是${h.assume}模拟出来的；对手下重注时，实际会比这个数低。</p>`;
}

$('btn-hint').addEventListener('click', () => {
  hintOn = !hintOn;
  localStorage.setItem('poker.hint', hintOn ? 'on' : 'off');
  clearHint();
  showHint();
});

// ---- 本手记录 ----

const inlineCards = (codes) => codes.map((c) => {
  const red = c[1] === 'h' || c[1] === 'd' ? 'red' : '';
  return `<span class="c ${red}">${c[0] === 'T' ? '10' : c[0]}${SUITS[c[1]]}</span>`;
}).join('');

function logLine(html, cls = '') {
  const li = document.createElement('li');
  li.className = cls;
  li.innerHTML = html;
  $('log').append(li);
  $('log').scrollTop = $('log').scrollHeight;
}

function logEvent(e) {
  if (e.type === 'hand') {
    $('log').innerHTML = '';
    logLine(e.text, 'head');
    logLine(`你的底牌 ${inlineCards(S.hole)}`, 'me');
  } else if (e.type === 'street') {
    logLine(`${e.name} ${inlineCards(e.board)} 底池 ${e.pot}`, 'head');
  } else if (e.type === 'showdown') {
    logLine('摊牌', 'head');
    for (const h of e.hands) logLine(`${S.seats[h.seat].name} ${inlineCards(h.cards)} ${h.made}`, h.seat === HUMAN ? 'me' : '');
  } else {
    logLine(e.text, e.seat === HUMAN ? 'me' : '');
  }
}

// ---- 播放 ----

/** 这个事件配哪个声音（没有就不出声）。 */
function soundFor(e) {
  if (e.type === 'hand') return 'deal';
  if (e.type === 'action') return e.allin ? 'allin' : e.kind; // fold / check / call / raise
  if (e.type === 'street') return e.cards.length > 1 ? 'flop' : 'turn';
  if (e.type === 'win') return e.winners.some((w) => w.seat === HUMAN) ? 'win' : 'lose';
  return e.type; // blind / showdown / rebuy；退款没有声音
}

/** 把一个事件画到桌上，并记进本手记录。 */
function applyEvent(e) {
  T = e.table;
  logEvent(e);
  sound.play(soundFor(e));
  if (e.type === 'hand') {
    resetView();
  } else if (e.type === 'rebuy') {
    view.said[e.seat] = '再买入';
  } else if (e.type === 'action') {
    view.said[e.seat] = e.said;
    view.acting = null;
  } else if (e.type === 'street') {
    view.said = {};
    view.fresh = e.cards;
  } else if (e.type === 'showdown') {
    for (const h of e.hands) view.shown[h.seat] = h;
  } else if (e.type === 'win') {
    for (const w of e.winners) view.won[w.seat] = (view.won[w.seat] || 0) + w.amount;
    const made = e.winners.map((w) => view.shown[w.seat]?.made).filter(Boolean)[0];
    view.banner.push(made ? `${e.text}（${made}）` : e.text);
  }
}

/** 显示一次回复：把新事件按节奏播一遍，然后按 waiting 决定下一步。 */
async function show(reply) {
  const mine = playing;
  if (!reply.ok) {
    setStatus(reply.error, true);
    return;
  }
  S = reply;
  for (const e of reply.events) {
    if (DELAY[e.type]) await pause(e.type);
    if (mine !== playing) return;
    applyEvent(e);
    render();
  }
  T = reply.table;
  if (reply.waiting === 'bot') {
    view.acting = reply.to_act;
    render();
    setStatus(`${reply.seats[reply.to_act].name} 在想…`);
    await pause('think');
    if (mine !== playing) return;
    show(call('step'));
  } else if (reply.waiting === 'you') {
    view.acting = HUMAN;
    render();
    showActions();
  } else {
    view.acting = null;
    view.settled = true;
    render();
    setStatus(reply.game_over ? `${reply.result.text}。${reply.game_over.text}` : `${reply.result.text}。`);
    logLine(reply.result.text, 'result');
    $('btn-next').hidden = reply.waiting !== 'next_hand';
    $('btn-next').innerHTML = `${reply.busted ? `再买入 ${reply.config.stack}，继续` : '下一手'}<kbd>空格</kbd>`;
    if (reply.busted) setStatus(`${reply.result.text}。你的筹码输光了，可以再买入一手。`);
    scheduleNext();
    if (reply.game_over) {
      // 有人输光了：这一局到此为止。先让你看一眼最后这手牌，再弹出战绩
      logLine(reply.game_over.text, 'result');
      $('over').hidden = false;
      await sleep(900);
      if (mine === playing) openSummary(reply.game_over.text, reply.stats);
    }
  }
}

// ---- 开局、重来、结束 ----

function newGame() {
  const reply = call('new_game', config);
  if (!reply.ok) return reply.error;
  playing += 1;
  ended = false;
  hideActions();
  resetView();
  $('setup').hidden = true;
  $('summary').hidden = true;
  localStorage.setItem(SAVED, JSON.stringify(config));
  show(reply);
  return null;
}

function endGame() {
  if (!S || ended) return;
  const reply = call('end'); // Python 那边也记下“结束了”，并把随机抽的对手风格公布出来
  if (!reply.ok) return;
  playing += 1; // 还在等的停顿醒来后自己退出
  ended = true;
  S = reply;
  view.acting = null;
  hideActions();
  render();
  setStatus('这一局已经结束。');
  $('over').hidden = false;
  openSummary('这一局的战绩', reply.stats);
}

const signed = (x, digits = 0) => (x ? `${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(digits)}` : '0');

function openSummary(title, st) {
  const cls = st.net > 0 ? 'up' : st.net < 0 ? 'down' : '';
  const rows = [
    ['手数', `打了 ${st.hands} 手，赢了 ${st.won} 手`],
    ['最大底池', st.biggest],
    ['筹码', `${st.buyins > 1 ? `买入 ${st.buyins} 次共 ${st.paid}` : st.start} → ${st.now} <span class="${cls}">${signed(st.net)}</span>`],
    ['合大盲', `${signed(st.net_bb, 1)} 个`],
  ];
  // 一局结束了，随机抽的对手到这时才知道是什么风格
  const rivals = S.seats.slice(1);
  if (rivals.every((seat) => seat.style)) {
    rows.unshift(['对手', rivals.map((seat) => (rivals.length > 1 ? `${seat.name} ${seat.style}` : seat.style)).join('、')]);
  }
  // 手数太少时“每百手”没有意义，Python 那边 20 手以后才给这个数
  if (st.bb100 !== null) rows.push(['每百手', `${signed(st.bb100)} 个大盲`]);
  $('summary-title').textContent = title;
  $('summary-body').innerHTML = `<dl class="stats">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>`;
  $('summary').hidden = false;
  $('summary-again').focus();
}

/** 第一下只是把按钮变成“确认…？”，三秒内再点一下才真的执行：免得手滑丢掉打到一半的牌。 */
function confirmButton(button, run) {
  const label = button.textContent;
  let timer = null;
  const disarm = () => {
    clearTimeout(timer);
    timer = null;
    button.textContent = label;
  };
  button.addEventListener('click', () => {
    if (timer === null) {
      button.textContent = `确认${label}？`;
      timer = setTimeout(disarm, 3000);
    } else {
      disarm();
      run();
    }
  });
}

confirmButton($('btn-restart'), () => { if (config) newGame(); });
confirmButton($('btn-end'), endGame);
$('btn-again').addEventListener('click', newGame);
$('summary-again').addEventListener('click', newGame);
$('btn-setup').addEventListener('click', openSetup);
$('summary-setup').addEventListener('click', openSetup);
$('btn-stats').addEventListener('click', () => openSummary('这一局的战绩', call('state').stats));
$('summary-close').addEventListener('click', () => { $('summary').hidden = true; });

// ---- 声音、自动发牌、节奏和快捷键 ----

function toggleButton(button, get, set) {
  const paint = () => button.setAttribute('aria-pressed', String(get()));
  button.addEventListener('click', () => { set(!get()); paint(); });
  paint();
}

toggleButton($('btn-sound'), () => sound.on, (value) => {
  sound.on = value;
  sound.play('call'); // 打开时响一声，让你知道音量
});
toggleButton($('btn-auto'), () => autoNext, (value) => {
  autoNext = value;
  localStorage.setItem('poker.auto', value ? 'on' : 'off');
  scheduleNext(); // 正停在一手牌结束的地方：打开就开始倒数，关掉就停下等你点
});

$('speed').value = String(speed);
if ($('speed').selectedIndex < 0) $('speed').value = '1';
$('speed').addEventListener('change', (e) => {
  speed = Number(e.target.value);
  localStorage.setItem('poker.speed', e.target.value);
});

const PRESET_KEYS = { m: 'min', h: 'half', p: 'pot', a: 'allin' };

document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  if (!$('setup').hidden || !$('summary').hidden) return; // 表单和战绩开着的时候不抢键盘
  if (e.target.closest('input[type="number"], select, textarea')) return;
  const key = e.key.toLowerCase();
  const visible = (id) => !$(id).hidden && !$(id).closest('[hidden]');
  if (key === 't') {
    $('btn-hint').click();
  } else if ((key === ' ' || key === 'enter' || key === 'n') && visible('btn-next')) {
    $('btn-next').click();
  } else if (visible('actions')) {
    if (key === 'f' && visible('btn-fold')) $('btn-fold').click();
    else if (key === 'c') $('btn-call').click();
    else if (key === 'r' && visible('raise')) $('btn-raise').click();
    else if (PRESET_KEYS[key] && visible('raise')) {
      const preset = S.legal.presets.find((p) => p.key === PRESET_KEYS[key]);
      if (preset) setRaise(preset.to);
    } else return;
  } else return;
  e.preventDefault();
});

// ---- 开局设置 ----

const OPTIONS = call('options'); // 能选哪些对手、默认值是什么，都由 Python 那边说了算
const STACKS = [50, 100, 200];   // 起始筹码：多少个大盲
const BLINDS = [[1, 2], [5, 10], [25, 50]];
const CHOICES = [OPTIONS.mystery, ...OPTIONS.opponents]; // “随机”排第一个，也是默认的
const SAVED = 'poker.config.v2'; // v2：默认对手改成了“随机”，旧版存下来的设置不再沿用
let draft = null;                // 表单里正在改的设置：{bots, stackBB, blind, rebuy}

function loadConfig() {
  try {
    const saved = JSON.parse(localStorage.getItem(SAVED));
    if (saved && Array.isArray(saved.bots)) return saved;
  } catch { /* 存坏了就用默认值 */ }
  return { ...OPTIONS.defaults };
}

function openSetup() {
  const from = config || loadConfig();
  const blind = BLINDS.findIndex(([sb, bb]) => sb === from.sb && bb === from.bb);
  const stackBB = from.stack / from.bb;
  draft = { bots: [...from.bots], stackBB: STACKS.includes(stackBB) ? stackBB : 100, blind: Math.max(blind, 0),
    rebuy: from.rebuy ?? OPTIONS.defaults.rebuy };
  $('bots-detail').open = draft.bots.some((key) => key !== OPTIONS.mystery.key); // 上次自己挑过风格：直接展开
  $('setup-error').textContent = '';
  $('setup-cancel').hidden = !S; // 还没开过局：只能开始，没有“取消”
  $('summary').hidden = true;
  renderSetup();
  $('setup').hidden = false;
}

function renderSetup() {
  const n = draft.bots.length;
  if (n > 1) draft.bots = draft.bots.map((k) => (k === 'a' ? OPTIONS.mystery.key : k)); // 蓝图 AI 只会单挑
  const secret = draft.bots.filter((k) => k === OPTIONS.mystery.key).length;
  $('bots-count').textContent = n;
  $('bots-less').disabled = n <= 1;
  $('bots-more').disabled = n >= OPTIONS.max_bots;
  $('bots-note').textContent = `${n === 1 ? '单挑' : `${n + 1} 人桌`} · ${
    secret === n ? '风格随机，打完才公布' : secret ? `${secret} 个风格随机` : '风格都是你挑的'}`;
  $('rebuy').checked = draft.rebuy;
  $('bots').innerHTML = draft.bots.map((key, i) => {
    const choices = CHOICES.map((o) => {
      const off = o.heads_up_only && n > 1;
      return `<option value="${o.key}" ${o.key === key ? 'selected' : ''} ${off ? 'disabled' : ''}>${o.name}${off ? '（只能单挑）' : ''}</option>`;
    }).join('');
    const about = CHOICES.find((o) => o.key === key).about;
    return `<div class="bot-row">
      <label for="bot-${i}">${n === 1 ? '机器人' : `机器人${i + 1}`}</label>
      <select id="bot-${i}" data-seat="${i}">${choices}</select>
      <small>${about}</small>
    </div>`;
  }).join('');
  const [, bb] = BLINDS[draft.blind];
  $('stack-choices').innerHTML = STACKS.map((x) => `<label><input type="radio" name="stack" value="${x}"
    ${x === draft.stackBB ? 'checked' : ''}>${x * bb}（${x} 大盲）</label>`).join('');
  $('blind-choices').innerHTML = BLINDS.map(([s, b], i) => `<label><input type="radio" name="blind" value="${i}"
    ${i === draft.blind ? 'checked' : ''}>${s} / ${b}</label>`).join('');
}

$('bots-less').addEventListener('click', () => { draft.bots.pop(); renderSetup(); });
$('bots-more').addEventListener('click', () => { draft.bots.push(draft.bots[draft.bots.length - 1]); renderSetup(); });
$('setup-form').addEventListener('change', (e) => {
  if (e.target.dataset.seat) draft.bots[Number(e.target.dataset.seat)] = e.target.value;
  if (e.target.name === 'stack') draft.stackBB = Number(e.target.value);
  if (e.target.name === 'blind') draft.blind = Number(e.target.value);
  if (e.target.id === 'rebuy') draft.rebuy = e.target.checked;
  renderSetup();
});
$('setup-cancel').addEventListener('click', () => { $('setup').hidden = true; });
$('setup-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const [sb, bb] = BLINDS[draft.blind];
  const before = config;
  config = { bots: draft.bots, stack: draft.stackBB * bb, sb, bb, rebuy: draft.rebuy };
  const error = newGame(); // 设置对不对由 Python 检查，不行就把原因写在表单里
  if (error) {
    config = before;
    $('setup-error').textContent = error;
  }
});

// 调试和自动检查用：在控制台里可以直接 poker.call('state')
window.poker = { call, sound, get state() { return S; }, set speed(v) { speed = v; } };

$('loading').hidden = true;
clearHint();
openSetup();
