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
let games = 0;         // 开过几局：换了一局，桌上的座位要重新摆

const pause = (kind) => sleep(DELAY[kind] * speed);

function resetView() {
  view = { acting: null, said: {}, shown: {}, won: {}, fresh: [], banner: [], settled: false, dealing: false };
}

// ---- 动画用的小工具 ----
// 动画只是好看：牌桌上的数都已经是事件发生之后的了，动画放不放、放到一半被打断，都不影响牌局。

const still = matchMedia('(prefers-reduced-motion: reduce)');
const noMotion = () => still.matches;
const tempo = () => Math.min(1.25, Math.max(0.45, speed)); // 动画跟着“节奏”快慢，但不会慢到拖沓、快到看不见
const EASE = 'cubic-bezier(0.2, 0.7, 0.3, 1)';
const DEAL_GAP = 70;   // 发牌：一张接一张，隔多少毫秒
const DEAL_FLY = 300;  // 一张牌从桌子中间飞到座位要多久
const SWEEP = 380;     // 一条街打完，各人面前的注收进底池要多久

function center(el) {
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
}

/** 只在内容变了的时候改页面：正在放的动画不会被下一次重画打断。 */
function put(el, html) {
  if (el.shown === html) return false;
  el.shown = html;
  el.innerHTML = html;
  return true;
}

/** 一枚筹码从 from 飞到 to（屏幕上的两个点），飞到就消失。 */
function fly(text, from, to, delay = 0) {
  if (noMotion()) return;
  const box = $('table').getBoundingClientRect();
  const chip = document.createElement('div');
  chip.className = 'bet';
  chip.textContent = text;
  chip.style.left = `${from.x - box.left}px`;
  chip.style.top = `${from.y - box.top}px`;
  $('fx').append(chip);
  const done = () => chip.remove();
  chip.animate([
    { transform: 'translate(-50%, -50%)', opacity: 1 },
    { opacity: 1, offset: 0.8 },
    { transform: `translate(calc(-50% + ${to.x - from.x}px), calc(-50% + ${to.y - from.y}px)) scale(0.7)`, opacity: 0 },
  ], { duration: SWEEP * tempo(), delay, easing: 'cubic-bezier(0.4, 0, 0.2, 1)', fill: 'both' }).finished.then(done, done);
}

// ---- 座位摆在哪 ----
// 每个座位两个 0～1 的数：在牌桌这个方框里从左到右、从上到下的位置（样式表负责换算，并保证不出框）。
// 另外两个数是“面前的注往哪个方向放”。你在正下方，其余的人顺时针排开（行动顺序也是顺时针）。

function wideSpot(i, n) { // 横屏：均匀排在一个椭圆上，注朝桌子中心放
  const at = (k) => Math.PI / 2 + (k * 2 * Math.PI) / n;
  const snap = (v) => (Math.abs(v) < 1e-9 ? 0 : v); // cos(90°) 算出来是 6e-17 而不是 0：不抹掉的话下面一除就跑到角上去了
  const [c, sn] = [snap(Math.cos(at(i))), snap(Math.sin(at(i)))];
  // 最靠边的那个座位正好贴到方框的左右两边（6 个人时不然会空出一截）；单挑时两个人都在正中，不用拉
  const reach = Math.max(...Array.from({ length: n }, (_, k) => Math.abs(snap(Math.cos(at(k)))))) || 1;
  return [0.5 + (0.5 * c) / reach, 0.5 + 0.5 * sn, -c, -sn];
}

// 竖屏：公共牌横在中间，几乎和桌面一样宽，所以对手排在它的上面和下面，两边各一列
const TALL = {
  2: [[0.5, 0]],
  3: [[0, 0.16], [1, 0.16]],
  4: [[0, 0.2], [0.5, 0], [1, 0.2]],
  5: [[0, 0.74], [0, 0.12], [1, 0.12], [1, 0.74]],
  6: [[0, 0.74], [0, 0.16], [0.5, 0], [1, 0.16], [1, 0.74]],
};

function tallSpot(i, n) {
  if (i === HUMAN) return [0.5, 1, 0, -1];
  const [x, y] = TALL[n][i - 1];
  if (x === 0.5) return [x, y, 0, 1];      // 正上方：注放在下面
  return [x, y, x < 0.5 ? 1 : -1, 0];      // 两边：注放在靠里的一侧
}

// ---- 画 ----

function cardHtml(code, cls = '') {
  if (!code) return `<span class="card back ${cls}"></span>`;
  const rank = code[0] === 'T' ? '10' : code[0];
  const red = code[1] === 'h' || code[1] === 'd' ? 'red' : '';
  return `<span class="card ${red} ${cls}"><b>${rank}</b><i>${SUITS[code[1]]}</i></span>`;
}

let seatEls = [];   // 每个座位在页面上的几块：只建一次，之后只改变了的地方
let seatsOf = -1;   // 这些座位是第几局的

function buildSeats() {
  const n = S.seats.length;
  $('seats').innerHTML = '';
  $('fx').innerHTML = '';
  seatEls = S.seats.map((seat, i) => {
    const [x, y, bx, by] = wideSpot(i, n);
    const [px, py, pbx, pby] = tallSpot(i, n);
    const root = document.createElement('div');
    root.style.cssText = `--x:${x.toFixed(4)};--y:${y.toFixed(4)};--bx:${bx.toFixed(4)};--by:${by.toFixed(4)};`
      + `--px:${px};--py:${py};--pbx:${pbx};--pby:${pby}`;
    root.innerHTML = `<div class="cards"></div>
      <div class="plate">
        <div class="tags"></div>
        <div class="name"></div>
        <div class="stack"><span class="num"></span><span class="delta"></span></div>
      </div>
      <div class="said"></div>
      <div class="bet" hidden></div>`;
    $('seats').append(root);
    const q = (selector) => root.querySelector(selector);
    return { root, cards: q('.cards'), plate: q('.plate'), tags: q('.tags'), name: q('.name'), num: q('.num'),
      delta: q('.delta'), said: q('.said'), bet: q('.bet'), key: '', stack: null, wager: 0, cls: '' };
  });
}

/** 座位上现在该放什么牌：''（没有）、'back'（两张背面）、或者亮出来的牌。 */
function cardsKey(i) {
  const seat = S.seats[i];
  if (seat.out) return '';
  if (i === HUMAN) return S.hole.join(' ');
  if (view.shown[i]) return view.shown[i].cards.join(' ');
  return T.in_hand[i] ? 'back' : '';
}

function renderCards(el, i) {
  const key = cardsKey(i);
  if (key === el.key && !view.dealing) return;
  const before = el.key;
  el.key = key;
  if (!key) {
    // 弃牌：两张牌往桌子中间一扔。别的情况（出局、新的一手）直接收走
    const cards = [...el.cards.children];
    if (before !== 'back' || view.dealing || noMotion() || !cards.length) { el.cards.innerHTML = ''; return; }
    const from = center(el.cards);
    const to = center($('pot'));
    const [dx, dy] = [(to.x - from.x) * 0.35, (to.y - from.y) * 0.35];
    Promise.all(cards.map((card) => card.animate(
      [{ opacity: 1 }, { transform: `translate(${dx}px, ${dy}px) rotate(18deg) scale(0.8)`, opacity: 0 }],
      { duration: 260 * tempo(), easing: 'ease-in', fill: 'forwards' }).finished))
      .catch(() => {}).then(() => { if (el.key === '') el.cards.innerHTML = ''; });
    return;
  }
  const size = i === HUMAN ? 'big' : '';
  el.cards.innerHTML = key === 'back'
    ? cardHtml(null, 'small') + cardHtml(null, 'small')
    : key.split(' ').map((c) => cardHtml(c, size)).join('');
  if (noMotion()) return;
  const cards = [...el.cards.children];
  if (view.dealing) {
    // 发牌：从桌子中间一张张飞过来，从庄家下一位开始，转两圈
    const n = S.seats.length;
    const live = S.seats.filter((seat) => !seat.out).length;
    const order = S.seats.slice(0, n).map((_, k) => (S.button + 1 + k) % n).filter((k) => !S.seats[k].out).indexOf(i);
    const from = center($('pot'));
    cards.forEach((card, round) => {
      const to = center(card);
      card.animate([
        { transform: `translate(${from.x - to.x}px, ${from.y - to.y}px) rotate(-25deg) scale(0.55)`, opacity: 0 },
        { opacity: 1, offset: 0.25 },
        { transform: 'none', opacity: 1 },
      ], { duration: DEAL_FLY * tempo(), delay: (round * live + order) * DEAL_GAP * tempo(), easing: EASE, fill: 'backwards' });
    });
  } else if (before === 'back') {
    // 摊牌：背面翻成正面
    cards.forEach((card, k) => card.animate(
      [{ transform: 'rotateY(90deg)' }, { transform: 'none' }],
      { duration: 240 * tempo(), delay: k * 90 * tempo(), easing: 'ease-out', fill: 'backwards' }));
  }
}

/** 发一圈牌一共要多久：发完再往下播，盲注不会和飞着的牌叠在一起。 */
function dealTime() {
  if (noMotion()) return 0;
  const live = S.seats.filter((seat) => !seat.out).length;
  return (2 * live * DEAL_GAP + DEAL_FLY) * tempo();
}

/** 筹码数变了：数字滚过去，不是跳过去。 */
function renderStack(el, value) {
  if (el.stack === value) return;
  const from = el.stack;
  el.stack = value;
  el.roll = (el.roll || 0) + 1;
  if (from === null || view.dealing || noMotion()) { el.num.textContent = value; return; }
  const [mine, start, ms] = [el.roll, performance.now(), 420 * tempo()];
  const tick = (now) => {
    if (el.roll !== mine) return;
    const t = Math.min(1, (now - start) / ms);
    el.num.textContent = Math.round(from + (value - from) * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/** 面前的注：新下的从名牌那儿滑出来，加注的时候跳一下。 */
function renderBet(el, value) {
  if (el.wager === value) return;
  const before = el.wager;
  el.wager = value;
  el.bet.hidden = value <= 0;
  if (value <= 0) return;
  el.bet.textContent = value;
  if (noMotion()) return;
  const [a, b] = [center(el.plate), center(el.bet)];
  const frames = before > 0
    ? [{ transform: 'translate(-50%, -50%) scale(1.25)' }, { transform: 'translate(-50%, -50%)' }]
    : [{ transform: `translate(calc(-50% + ${a.x - b.x}px), calc(-50% + ${a.y - b.y}px)) scale(0.5)`, opacity: 0.2 },
      { transform: 'translate(-50%, -50%)', opacity: 1 }];
  el.bet.animate(frames, { duration: 240 * tempo(), easing: EASE });
}

function renderSeats() {
  if (seatsOf !== games || seatEls.length !== S.seats.length) {
    buildSeats();
    seatsOf = games;
  }
  S.seats.forEach((seat, i) => {
    const el = seatEls[i];
    const folded = !seat.out && !T.in_hand[i];
    const allin = T.in_hand[i] && T.stacks[i] === 0 && !view.settled;
    const cls = ['seat', i === HUMAN ? 'me' : '', seat.out ? 'out' : '', folded ? 'folded' : '',
      view.acting === i ? 'acting' : '', view.won[i] ? 'winner' : ''].filter(Boolean).join(' ');
    if (el.cls !== cls) el.root.className = el.cls = cls;
    const tags = [];
    if (!seat.out) {
      if (i === S.button) tags.push('<span class="tag dealer">庄</span>');
      if (i === S.sb_seat) tags.push('<span class="tag">小盲</span>');
      if (i === S.bb_seat) tags.push('<span class="tag">大盲</span>');
    }
    put(el.tags, tags.join(''));
    put(el.name, seat.name + (seat.style ? `<span>${seat.style}</span>` : ''));
    let said = view.said[i] || '';
    if (seat.out) said = '出局';
    else if (view.shown[i]) said = view.shown[i].made;
    else if (folded) said = '弃牌';
    else if (view.acting === i && i !== HUMAN) said = '<span class="dots" aria-label="在想"><i></i><i></i><i></i></span>'; // 又轮到他：上一次说的话让位
    else if (allin && !said) said = '全下';
    put(el.said, said);
    // 分钱时先显示从池里拿到多少；这手牌结清以后换成每个人的净输赢
    const net = view.settled ? S.result.deltas[i] : 0;
    let delta = '';
    if (net) delta = `<span class="delta ${net > 0 ? 'up' : 'down'}">${net > 0 ? '+' : '−'}${Math.abs(net)}</span>`;
    else if (view.won[i]) delta = `<span class="delta up">+${view.won[i]}</span>`;
    put(el.delta, delta);
    renderStack(el, T.stacks[i]);
    renderCards(el, i);
    renderBet(el, T.bets[i]);
  });
  view.dealing = false;
}

let boardShown = []; // 桌上五个位置现在各画着什么

function renderBoard() {
  const board = $('board');
  if (board.children.length !== 5) {
    board.innerHTML = '<span class="card slot"></span>'.repeat(5);
    boardShown = [];
  }
  let turned = 0;
  for (let k = 0; k < 5; k += 1) {
    const code = T.board[k] || '';
    if ((boardShown[k] || '') === code) continue;
    boardShown[k] = code;
    board.children[k].outerHTML = code ? cardHtml(code) : '<span class="card slot"></span>';
    if (code && view.fresh.includes(code) && !noMotion()) {
      // 翻牌三张一张接一张翻开
      board.children[k].animate(
        [{ transform: 'translateY(-0.5rem) rotateY(90deg)', opacity: 0.4 }, { transform: 'none', opacity: 1 }],
        { duration: 280 * tempo(), delay: turned * 110 * tempo(), easing: 'ease-out', fill: 'backwards' });
      turned += 1;
    }
  }
  if (put($('pot'), `底池 <b>${T.pot}</b>`) && !noMotion()) {
    $('pot').lastElementChild.animate([{ transform: 'scale(1.3)' }, { transform: 'none' }], { duration: 220, easing: 'ease-out' });
  }
  put($('banner'), view.banner.map((line) => `<div>${line}</div>`).join(''));
}

/** 一条街打完（或者有人赢了）：各人面前的注先收进底池。有东西要收就返回 true，播放的人等它飞完。 */
function sweep(e) {
  if (!T || e.type === 'hand' || noMotion() || seatsOf !== games) return false;
  if (!e.table.bets.every((b) => b === 0)) return false;
  const to = center($('pot'));
  let any = false;
  seatEls.forEach((el) => {
    if (el.wager <= 0) return;
    fly(el.wager, center(el.bet), to);
    el.wager = 0;
    el.bet.hidden = true;
    any = true;
  });
  return any;
}

function render() {
  if (!S) return;
  // 随机抽的对手，风格要到这一局结束才知道
  const styles = S.seats.slice(1).map((seat) => seat.style);
  const rivals = styles.every(Boolean) ? styles.join('、') : `${styles.length} 个对手`;
  $('meta').textContent = `第 ${S.hand_no} 手 · 盲注 ${S.sb}/${S.bb} · 你 对 ${rivals}`;
  renderBoard(); // 先画中间：发牌、收筹码的动画要量底池在哪
  renderSeats();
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
  $('controls').classList.add('live');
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
  $('controls').classList.remove('live');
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
  $('hint-brief').textContent = '';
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
  // 单挑时蓝图 AI 在这个局面各个动作打几成：它排在最前面；按赔率算的那条建议退到第二行
  const mix = h.blueprint && h.blueprint.mix;
  const top = mix && mix[0];
  const odds = `胜率 ${pct(h.equity)}${h.to_call ? `，至少要 ${pct(h.need)}` : ''}`;
  // 屏幕窄的时候提示面板在牌桌下面，操作栏里留一行最要紧的
  $('hint-brief').innerHTML = top ? `蓝图 <b>${top.label}</b> ${pct(top.share)} · ${odds}` : `建议 <b>${h.advice}</b> · ${odds}`;
  let head = `<p class="advice"><b>${h.advice}</b><span>${h.reason}</span></p>`;
  let tail = '';
  if (top) {
    const rows = mix.map((m) => {
      const pick = m.kind === 'raise' ? ` data-to="${m.amount}" title="点一下把数额调到 ${m.amount}"` : '';
      return `<div class="mix-row"${pick}><span>${m.label}</span><span class="mix-bar"><i style="width:${m.share * 100}%"></i></span><span>${pct(m.share)}</span></div>`;
    }).join('');
    head = `<p class="advice"><b>${top.label}</b><span>蓝图 AI 在这个局面 ${pct(top.share)} 的时候这么打</span></p>
      <div class="mix">${rows}</div>
      <p class="second">只看赔率的话：<b>${h.advice}</b>。${h.reason}</p>`;
    tail = '<p class="hint-note">蓝图是自己和自己打牌练出来的，按比例随机出牌：照着比例混着打，对手才摸不准你。它只认识满池和全下两种加注。</p>';
  } else if (h.blueprint) {
    const why = { table: '蓝图 AI 只练过单挑，多人桌的建议是按赔率算的。',
      off_tree: '这手牌的打法超出了蓝图 AI 练过的范围（比如一条街里加注太多次），这次的建议是按赔率算的。',
      unseen: '蓝图 AI 训练时没走到过这个局面，这次的建议是按赔率算的。' }[h.blueprint.why];
    tail = why ? `<p class="hint-note">${why}</p>` : '';
  }
  const short = h.to_call > 0 && h.equity < h.need;
  const need = h.to_call ? `<div class="need" style="left:${h.need * 100}%" data-label="至少 ${pct(h.need)}"></div>` : '';
  $('hint').innerHTML = `
    ${head}
    <div class="meter" title="估算胜率 ${pct(h.equity)}">
      <div class="fill ${short ? 'short' : ''}" style="width:${h.equity * 100}%"></div>${need}
    </div>
    <dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>
    <p class="hint-note">胜率是${h.assume}模拟出来的；对手下重注时，实际会比这个数低。</p>${tail}`;
}

// 点蓝图打法里的一行加注：把数额调过去（不替你出手）
$('hint').addEventListener('click', (e) => {
  const row = e.target.closest('.mix-row[data-to]');
  if (row && S && S.waiting === 'you' && !$('raise').hidden && S.legal.raise_min < S.legal.raise_max) setRaise(row.dataset.to);
});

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
    view.dealing = true;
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
    for (const w of e.winners) {
      view.won[w.seat] = (view.won[w.seat] || 0) + w.amount;
      if (seatEls[w.seat] && seatsOf === games) fly(`+${w.amount}`, center($('pot')), center(seatEls[w.seat].plate)); // 底池推给赢家
    }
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
  if (reply.events.length) setStatus(''); // “某某在想…”到他行动为止，不留到发下一张牌的时候
  for (const e of reply.events) {
    if (DELAY[e.type]) await pause(e.type);
    if (mine !== playing) return;
    if (sweep(e)) {
      await sleep(SWEEP * tempo() * 0.8);
      if (mine !== playing) return;
    }
    applyEvent(e);
    render();
    if (e.type === 'hand') {
      await sleep(dealTime());
      if (mine !== playing) return;
    }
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
  games += 1;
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
