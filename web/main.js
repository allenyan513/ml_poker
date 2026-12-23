// 德州扑克网页端。规则、机器人、提示全在 Pyodide 里跑的同一份 Python（holdem），
// 这里只做三件事：把 holdem.webapi.Session 返回的 JSON 画出来、按节奏播放事件、把你的点击变成动作。
// 页面自己不算筹码、不判断输赢：每个事件都带着“这件事发生之后的牌桌”，照着画就行。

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
  const text = session[method](...args.map((a) => (typeof a === 'object' ? JSON.stringify(a) : a)));
  return JSON.parse(text);
}

// ---- 页面上的状态 ----

const DELAY = { think: 700, blind: 250, street: 650, refund: 450, showdown: 700, win: 650 }; // 毫秒
let speed = 1;         // 停顿的倍数：0 = 不停
let config = { bots: ['t'] };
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
    const angle = Math.PI / 2 + (i * 2 * Math.PI) / n;
    const x = 50 + 46 * Math.cos(angle);
    const y = 50 + 52 * Math.sin(angle);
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
    if (T.bets[i] > 0) {
      const bx = 50 + 30 * Math.cos(angle);
      const by = 50 + 29 * Math.sin(angle);
      bet = `<div class="bet" style="left:${bx}%;top:${by}%">${T.bets[i]}</div>`;
    }
    return `<div class="${cls}" style="left:${x}%;top:${y}%">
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
  $('meta').textContent = `第 ${S.hand_no} 手 · 盲注 ${S.sb}/${S.bb}`;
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
  $('btn-call').textContent = lg.check ? '过牌' : `跟注 ${lg.call}${lg.call_allin ? '（全下）' : ''}`;
  const canRaise = lg.raise_max > 0;
  $('raise').hidden = !canRaise;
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
      .map((p) => `<button type="button" class="btn small" data-to="${p.to}">${p.label}</button>`).join('');
    const start = lg.presets.find((p) => p.key === 'half') || lg.presets[0];
    setRaise(start.to);
  }
  setStatus('轮到你了');
  setTimeout(showHint, 0); // 先让按钮出来，再算提示（要模拟几千局）
}

function setRaise(value) {
  const lg = S.legal;
  const to = Math.max(lg.raise_min, Math.min(lg.raise_max, Math.round(Number(value) || 0)));
  $('raise-range').value = to;
  $('raise-num').value = to;
  const word = to === lg.raise_max ? '全下' : lg.opening ? '下注' : '加注到';
  $('btn-raise').textContent = `${word} ${to}`;
  $('btn-raise').dataset.to = to;
}

function hideActions() {
  $('actions').hidden = true;
  $('btn-next').hidden = true;
  clearHint();
}

function act(action) {
  if (!S || S.waiting !== 'you') return;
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
$('presets').addEventListener('click', (e) => {
  const button = e.target.closest('button[data-to]');
  if (button) setRaise(button.dataset.to);
});
$('btn-next').addEventListener('click', () => {
  if (!S || S.waiting !== 'next_hand') return;
  hideActions();
  show(call('next_hand'));
});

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

/** 把一个事件画到桌上，并记进本手记录。 */
function applyEvent(e) {
  T = e.table;
  logEvent(e);
  if (e.type === 'hand') {
    resetView();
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
  }
}

function newGame() {
  playing += 1;
  hideActions();
  resetView();
  show(call('new_game', config));
}

// 调试和自动检查用：在控制台里可以直接 poker.call('state')
window.poker = { call, newGame, get state() { return S; }, set speed(v) { speed = v; } };

$('loading').hidden = true;
clearHint();
newGame();
