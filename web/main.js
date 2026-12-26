// Texas hold'em in the browser. Rules, bots and hints all come from the same Python (holdem) running in Pyodide.
// This file does three things: draws the JSON that holdem.webapi.Session returns, plays events at a steady
// pace, and turns your clicks into actions. The page never counts chips or decides who won: every event
// carries "the table after this event", so it just draws that.

import { sound, voice } from './sound.js';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const SUITS = { s: '♠', h: '♥', d: '♦', c: '♣' };
const HUMAN = 0;

// ---- start Pyodide, load holdem ----

let session;
try {
  $('loading-text').textContent = 'Loading the Python runtime…';
  const zipPromise = fetch('holdem.zip').then((r) => r.arrayBuffer()); // downloads alongside the runtime
  const pyodide = await loadPyodide();
  $('loading-text').textContent = 'Loading the game code…';
  pyodide.unpackArchive(await zipPromise, 'zip');
  session = pyodide.pyimport('holdem.webapi').Session();
} catch (err) {
  $('loading').classList.add('failed');
  $('loading-text').textContent = `Failed to load: ${err}`;
  throw err;
}

/** Call one Session method. Arguments and return values are JSON; a request that cannot be done returns {ok: false, error}. */
function call(method, ...args) {
  try {
    const text = session[method](...args.map((a) => (typeof a === 'object' ? JSON.stringify(a) : a)));
    return JSON.parse(text);
  } catch (err) { // a real exception on the Python side (should not happen): keep it in the console and say so on the page
    console.error(err);
    return { ok: false, error: `Something went wrong: ${String(err).trim().split('\n').pop()}` };
  }
}

// ---- page state ----

const DELAY = { think: 700, rebuy: 450, blind: 250, street: 650, refund: 450, showdown: 700, win: 650 }; // milliseconds
const NEXT_DELAY = { fold: 2400, showdown: 4200 }; // from the end of a hand to the automatic next deal: a showdown gets more time to read the cards
let speed = Number(localStorage.getItem('poker.speed')) || 1; // multiplier for the pauses; smaller is faster
let config = null;     // this game's settings: {bots, stack, sb, bb, rebuy}
let ended = false;     // "End" was clicked: the table stays on screen, but no more actions
let S = null;          // the latest reply: seats, your hole cards, legal actions, result…
let T = null;          // the table as drawn right now (stacks, bets this round, pot, board)
let view = {};         // display-only things: who is thinking, who just said what, which cards are shown
let playing = 0;       // plus one per game: a pause left over from an old game wakes up, sees a mismatch and quits
let games = 0;         // how many games have been started: on a new game the seats on the table are laid out again

const pause = (kind) => sleep(DELAY[kind] * speed);

function resetView() {
  view = { acting: null, said: {}, shown: {}, won: {}, fresh: [], banner: [], settled: false, dealing: false };
}

// ---- small tools for animation ----
// Animation is only for looks: the numbers on the table are already those after the event, so whether an
// animation plays, or is cut off halfway, makes no difference to the game.

const still = matchMedia('(prefers-reduced-motion: reduce)');
const noMotion = () => still.matches;
const tempo = () => Math.min(1.25, Math.max(0.45, speed)); // animations follow the "Pace", but never so slow they drag or so fast you miss them
const EASE = 'cubic-bezier(0.2, 0.7, 0.3, 1)';
const DEAL_GAP = 70;   // dealing: one card after another, this many milliseconds apart
const DEAL_FLY = 300;  // how long a card takes to fly from the middle of the table to a seat
const SWEEP = 380;     // how long it takes, when a street is over, to sweep everyone's bets into the pot

// On an upright phone the stylesheet turns the whole page a quarter clockwise (see "phones" in style.css). The browser
// still reports positions as they are on the screen, while the flying chips and cards are placed inside the turned page.
// place() converts a point on the screen into the page's own left / top; when the page is not turned it changes nothing.
const turned = matchMedia('(pointer: coarse) and (orientation: portrait) and (max-width: 520px)');
function place(x, y) {
  return turned.matches ? { x: y, y: innerWidth - x } : { x, y };
}

function center(el) {
  const r = el.getBoundingClientRect();
  return place(r.left + r.width / 2, r.top + r.height / 2);
}

/** Change the page only when the content changed: a running animation is not cut off by the next redraw. */
function put(el, html) {
  if (el.shown === html) return false;
  el.shown = html;
  el.innerHTML = html;
  return true;
}

/** A chip flies from from to to (two points on the screen) and disappears when it arrives. */
function fly(text, from, to, delay = 0) {
  if (noMotion()) return;
  const rect = $('table').getBoundingClientRect();
  const box = turned.matches ? place(rect.right, rect.top) : place(rect.left, rect.top); // the table's own top-left corner
  const chip = document.createElement('div');
  chip.className = 'bet';
  chip.textContent = text;
  chip.style.left = `${from.x - box.x}px`;
  chip.style.top = `${from.y - box.y}px`;
  $('fx').append(chip);
  const done = () => chip.remove();
  chip.animate([
    { transform: 'translate(-50%, -50%)', opacity: 1 },
    { opacity: 1, offset: 0.8 },
    { transform: `translate(calc(-50% + ${to.x - from.x}px), calc(-50% + ${to.y - from.y}px)) scale(0.7)`, opacity: 0 },
  ], { duration: SWEEP * tempo(), delay, easing: 'cubic-bezier(0.4, 0, 0.2, 1)', fill: 'both' }).finished.then(done, done);
}

// ---- where the seats go ----
// Two numbers from 0 to 1 per seat: its position inside the table box, left to right and top to bottom
// (the stylesheet does the conversion and keeps it inside the box). Two more numbers say which way the
// bet in front of the seat is placed. You sit at the bottom, the others go round clockwise (the order of
// play is clockwise too).

function wideSpot(i, n) { // landscape: spread evenly on an ellipse, bets placed towards the table centre
  const at = (k) => Math.PI / 2 + (k * 2 * Math.PI) / n;
  const snap = (v) => (Math.abs(v) < 1e-9 ? 0 : v); // cos(90°) comes out as 6e-17, not 0: left as is, the division below would send the seat into a corner
  const [c, sn] = [snap(Math.cos(at(i))), snap(Math.sin(at(i)))];
  // The outermost seat touches the left and right edges of the box exactly (with 6 players there would
  // otherwise be a gap); heads-up both players are dead centre and need no stretching
  const reach = Math.max(...Array.from({ length: n }, (_, k) => Math.abs(snap(Math.cos(at(k)))))) || 1;
  return [0.5 + (0.5 * c) / reach, 0.5 + 0.5 * sn, -c, -sn];
}

// Portrait: the board lies across the middle, almost as wide as the table, so the opponents go above and below it, one column on each side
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
  if (x === 0.5) return [x, y, 0, 1];      // top centre: the bet goes below
  return [x, y, x < 0.5 ? 1 : -1, 0];      // the sides: the bet goes on the inner side
}

// ---- drawing ----

function cardHtml(code, cls = '') {
  if (!code) return `<span class="card back ${cls}"></span>`;
  const rank = code[0] === 'T' ? '10' : code[0];
  const red = code[1] === 'h' || code[1] === 'd' ? 'red' : '';
  return `<span class="card ${red} ${cls}"><b>${rank}</b><i>${SUITS[code[1]]}</i></span>`;
}

let seatEls = [];   // each seat's pieces on the page: built once, after that only what changed is touched
let seatsOf = -1;   // which game these seats belong to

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

/** Which cards belong on the seat now: '' (none), 'back' (two face-down cards), or the cards shown. */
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
    // Fold: the two cards are tossed towards the middle of the table. Otherwise (out, a new hand) they are just taken away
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
    // Dealing: cards fly in one by one from the middle of the table, starting left of the button, two rounds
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
    // Showdown: face-down cards flip face up
    cards.forEach((card, k) => card.animate(
      [{ transform: 'rotateY(90deg)' }, { transform: 'none' }],
      { duration: 240 * tempo(), delay: k * 90 * tempo(), easing: 'ease-out', fill: 'backwards' }));
  }
}

/** How long dealing one round takes: play on only after it, so the blinds do not overlap the flying cards. */
function dealTime() {
  if (noMotion()) return 0;
  const live = S.seats.filter((seat) => !seat.out).length;
  return (2 * live * DEAL_GAP + DEAL_FLY) * tempo();
}

/** The stack changed: the number rolls to the new value instead of jumping. */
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

/** The bet in front of a seat: a new one slides out from the name plate, a raise makes it pop. */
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
      if (i === S.button) tags.push('<span class="tag dealer">BTN</span>');
      if (i === S.sb_seat) tags.push('<span class="tag">SB</span>');
      if (i === S.bb_seat) tags.push('<span class="tag">BB</span>');
    }
    put(el.tags, tags.join(''));
    put(el.name, seat.name + (seat.level ? `<span>${seat.style || seat.level}</span>` : '')); // the level while playing, the character once the game is over
    let said = view.said[i] || '';
    if (seat.out) said = 'Out';
    else if (view.shown[i]) said = view.shown[i].made;
    else if (folded) said = 'Folded';
    else if (view.acting === i && i !== HUMAN) said = '<span class="dots" aria-label="thinking"><i></i><i></i><i></i></span>'; // his turn again: what he said last time makes way
    else if (allin && !said) said = 'All-in';
    put(el.said, said);
    // During the payout show what each player takes from the pot; once the hand is settled, switch to net win or loss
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

let boardShown = []; // what is drawn right now in each of the five places on the table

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
      // The three flop cards turn over one after another
      board.children[k].animate(
        [{ transform: 'translateY(-0.5rem) rotateY(90deg)', opacity: 0.4 }, { transform: 'none', opacity: 1 }],
        { duration: 280 * tempo(), delay: turned * 110 * tempo(), easing: 'ease-out', fill: 'backwards' });
      turned += 1;
    }
  }
  if (put($('pot'), `Pot <b>${T.pot}</b>`) && !noMotion()) {
    $('pot').lastElementChild.animate([{ transform: 'scale(1.3)' }, { transform: 'none' }], { duration: 220, easing: 'ease-out' });
  }
  put($('banner'), view.banner.map((line) => `<div>${line}</div>`).join(''));
}

/** A street is over (or someone has won): the bets in front of the seats go into the pot first. Returns true when there is something to sweep, and the caller waits for it to land. */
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
  const n = S.seats.length - 1;
  $('meta').textContent = `Hand ${S.hand_no} · Blinds ${S.sb}/${S.bb} · ${n === 1 ? `heads-up · ${S.seats[1].level}` : `${n + 1} players`}`;
  renderBoard(); // draw the middle first: the dealing and chip-sweeping animations need to measure where the pot is
  renderSeats();
  view.fresh = [];
}

function setStatus(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}

// ---- your controls ----

function showActions() {
  const lg = S.legal;
  $('btn-next').hidden = true;
  $('actions').hidden = false;
  $('btn-fold').hidden = !lg.fold;
  $('btn-call').innerHTML = `${lg.check ? 'Check' : `Call ${lg.call}${lg.call_allin ? ' (all-in)' : ''}`}<kbd>C</kbd>`;
  const canRaise = lg.raise_max > 0;
  $('raise').hidden = !canRaise;
  $('btn-raise').hidden = !canRaise;
  if (canRaise) {
    const fixed = lg.raise_min === lg.raise_max; // only enough for all-in: no amount to choose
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
  setStatus('Your turn');
  $('controls').classList.add('live');
  sound.play('yourturn');
  setTimeout(showHint, 0); // show the buttons first, then work out the hint (it simulates a few thousand deals)
}

function setRaise(value) {
  const lg = S.legal;
  const to = Math.max(lg.raise_min, Math.min(lg.raise_max, Math.round(Number(value) || 0)));
  $('raise-range').value = to;
  $('raise-num').value = to;
  const word = to === lg.raise_max ? 'All-in' : lg.opening ? 'Bet' : 'Raise to';
  $('btn-raise').innerHTML = `${word} ${to}<kbd>R</kbd>`;
  $('btn-raise').dataset.to = to;
}

function hideActions() {
  $('actions').hidden = true;
  $('btn-next').hidden = true;
  $('btn-next').classList.remove('auto');
  $('over').hidden = true;
  $('controls').classList.remove('live');
  setStatus(''); // "Your turn" must not linger while someone else is acting
  clearHint();
}

function act(action) {
  if (!S || ended || S.waiting !== 'you') return;
  const reply = call('act', action);
  if (!reply.ok) {
    setStatus(reply.error, true); // the reason given by the engine; the buttons stay so you can choose again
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
  setRaise(e.target.value); // type a number and just press Enter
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

// ---- auto-deal the next hand ----

let autoNext = localStorage.getItem('poker.auto') !== 'off';
let nextTicket = 0; // plus one per schedule: an old wait wakes up, sees a mismatch and does not deal

let held = false;   // the mouse rests on the "Next hand" button: the countdown stands still so you can look at the table

/** After a hand, wait a moment and deal the next one; the button shows a progress bar meanwhile, click it or press Space to deal now.
 *  Resting the mouse on the button holds the countdown (and the bar) until the mouse leaves. */
async function scheduleNext() {
  const button = $('btn-next');
  button.classList.remove('auto');
  nextTicket += 1;
  // When you are out of chips you first decide whether to rebuy, so nothing moves on automatically
  if (!autoNext || !S || ended || S.waiting !== 'next_hand' || S.busted) return;
  const reply = S;
  const ticket = nextTicket;
  const wait = (reply.result.showdown ? NEXT_DELAY.showdown : NEXT_DELAY.fold) * speed;
  button.style.setProperty('--wait', `${wait}ms`);
  void button.offsetWidth; // restart the progress bar animation from the beginning
  button.classList.add('auto');
  const TICK = 50;
  let left = wait;
  while (left > 0) {
    await sleep(Math.min(TICK, left));
    if (ticket !== nextTicket || S !== reply || !autoNext) return;
    if (!held) left -= TICK;
  }
  goNext();
}

function hold(on) {
  held = on;
  $('btn-next').classList.toggle('held', on);
}
$('btn-next').addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') hold(true); }); // a finger has no hover: a tap deals
$('btn-next').addEventListener('pointerleave', () => hold(false));

// ---- hints ----

let hintOn = localStorage.getItem('poker.hint') !== 'off';
const pct = (x) => `${Math.round(x * 100)}%`;

function clearHint() {
  $('btn-hint').textContent = hintOn ? 'Turn off' : 'Turn on';
  $('btn-hint').setAttribute('aria-pressed', String(hintOn));
  $('hint').innerHTML = `<p class="muted">${hintOn ? 'When it is your turn, pot odds, equity and advice show up here.' : 'Hints are off.'}</p>`;
  $('hint-brief').textContent = '';
}

// ---- range table: the blueprint's play with every starting hand at this preflop spot ----
const RANKS = 'AKQJT98765432';
const PARTS = [['allin', 'All-in', 3], ['raise', 'Raise', 2], ['passive', '', 1], ['fold', 'Fold', 0]]; // drawn left to right in a cell
let rangeOpen = localStorage.getItem('poker.range') === 'open';
let chartNow = null;

/** Row r, column c of the chart: pairs on the diagonal, suited hands above it, offsuit below. */
const cellName = (r, c) => (r === c ? RANKS[r] + RANKS[c] : r < c ? `${RANKS[r]}${RANKS[c]}s` : `${RANKS[c]}${RANKS[r]}o`);

function rangeLine(chart, r, c) {
  const cell = chart.cells[r][c];
  const name = cellName(r, c);
  if (!cell) return `<b>${name}</b> never reached in training`;
  const passive = chart.passive === 'call' ? 'Call' : 'Check';
  const parts = PARTS.map(([key, label, i]) => [key === 'passive' ? passive : label, cell[i]]).filter(([, v]) => v >= 5);
  return `<b>${name}</b>${name === chart.hand ? ' (your hand)' : ''} · ${parts.map(([label, v]) => `${label} ${Math.round(v / 10)}%`).join(' · ')}`;
}

function rangeHtml(chart) {
  const passive = chart.passive === 'call' ? 'Call' : 'Check';
  let cells = '<span></span>' + [...RANKS].map((k) => `<span class="range-rank">${k}</span>`).join('');
  let mine = [0, 0];
  chart.cells.forEach((row, r) => {
    cells += `<span class="range-rank">${RANKS[r]}</span>`;
    row.forEach((cell, c) => {
      const name = cellName(r, c);
      if (name === chart.hand) mine = [r, c];
      let at = 0;
      const stops = cell ? PARTS.map(([key, , i]) => {
        const from = at;
        at += cell[i] / 10;
        return `var(--range-${key}) ${from}% ${at}%`;
      }).join(', ') : '';
      const paint = cell ? ` style="background: linear-gradient(to right, ${stops})"` : '';
      cells += `<i class="range-cell${name === chart.hand ? ' mine' : ''}${cell ? '' : ' blank'}" data-r="${r}" data-c="${c}"${paint}></i>`;
    });
  });
  const legend = PARTS.map(([key, label]) => `<span><i style="background: var(--range-${key})"></i>${key === 'passive' ? passive : label}</span>`).join('');
  return `<details class="range"${rangeOpen ? ' open' : ''}>
      <summary>Range table <small>the Blueprint AI with every starting hand here</small></summary>
      <div class="range-grid" role="img" aria-label="The Blueprint AI's play with each of the 169 starting hands at this spot">${cells}</div>
      <p class="range-line" id="range-line">${rangeLine(chart, mine[0], mine[1])}</p>
      <p class="range-legend">${legend}</p>
      <p class="hint-note">Pairs run down the diagonal, suited hands are above it, offsuit hands below. Point at a square to read it; yours has the outline. This is how this site's AI plays, not a solver's answer: it trained for 16 minutes at 100 big blinds, so single squares can be off.</p>
    </details>`;
}

function showHint() {
  if (!hintOn || !S || S.waiting !== 'you' || $('actions').hidden) return;
  const reply = call('hint');
  if (!reply.ok) return;
  const h = reply.hint;
  const facts = [];
  if (h.to_call) {
    facts.push(['Pot odds', `${h.ratio.toFixed(1)} : 1 <small>pot ${h.pot}, ${h.to_call} to call</small>`]);
    facts.push(['Need at least', `${pct(h.need)} <small>equity at which a call breaks even</small>`]);
  } else {
    facts.push(['Pot', `${h.pot} <small>no bet yet, you can check for free</small>`]);
  }
  facts.push(['Est. equity', pct(h.equity)]);
  if (h.to_call) facts.push(['Call EV', `${h.ev_call >= 0 ? '+' : '−'}${Math.abs(h.ev_call).toFixed(1)} <small>chips, compared with folding</small>`]);
  facts.push(['Your hand', h.made]);
  if (h.outs.length) {
    const groups = h.outs.map((o) => `${o.name} ×${o.count}`).join(', ');
    facts.push(['Next card', `${groups} <small>cards that improve you, ${pct(h.outs_chance)} chance</small>`]);
  }
  // Heads-up, the share of each action the Blueprint AI plays in this spot: it comes first; the advice worked out from pot odds moves to the second line
  const mix = h.blueprint && h.blueprint.mix;
  chartNow = (h.blueprint && h.blueprint.chart) || null;
  const range = chartNow ? rangeHtml(chartNow) : '';
  const top = mix && mix[0];
  const odds = `equity ${pct(h.equity)}${h.to_call ? `, need ${pct(h.need)}` : ''}`;
  // On a narrow screen the hint panel sits below the table, so the action bar keeps one line with the essentials
  $('hint-brief').innerHTML = top ? `Blueprint <b>${top.label}</b> ${pct(top.share)} · ${odds}` : `Advice <b>${h.advice}</b> · ${odds}`;
  let head = `<p class="advice"><b>${h.advice}</b><span>${h.reason}</span></p>`;
  let tail = '';
  if (top) {
    const rows = mix.map((m) => {
      const pick = m.kind === 'raise' ? ` data-to="${m.amount}" title="Click to set the amount to ${m.amount}"` : '';
      return `<div class="mix-row"${pick}><span>${m.label}</span><span class="mix-bar"><i style="width:${m.share * 100}%"></i></span><span>${pct(m.share)}</span></div>`;
    }).join('');
    head = `<p class="advice"><b>${top.label}</b><span>The Blueprint AI plays this ${pct(top.share)} of the time in this spot</span></p>
      <div class="mix">${rows}</div>
      <p class="second">Going by pot odds alone: <b>${h.advice}</b>. ${h.reason}</p>`;
    tail = '<p class="hint-note">The blueprint was trained by playing against itself and picks its actions at random in these proportions: mix your play the same way and opponents cannot read you. The only raises it knows are pot and all-in.</p>';
  } else if (h.blueprint) {
    const why = { table: 'The Blueprint AI only trained heads-up; at a multi-player table the advice is worked out from pot odds.',
      off_tree: 'This hand has gone beyond what the Blueprint AI trained on (for example too many raises on one street), so this advice is worked out from pot odds.',
      unseen: 'The Blueprint AI never reached this spot in training, so this advice is worked out from pot odds.' }[h.blueprint.why];
    tail = why ? `<p class="hint-note">${why}</p>` : '';
  }
  const short = h.to_call > 0 && h.equity < h.need;
  const need = h.to_call ? `<div class="need" style="left:${h.need * 100}%" data-label="min ${pct(h.need)}"></div>` : '';
  $('hint').innerHTML = `
    ${head}
    <div class="meter" title="Estimated equity ${pct(h.equity)}">
      <div class="fill ${short ? 'short' : ''}" style="width:${h.equity * 100}%"></div>${need}
    </div>
    ${range}
    <dl class="facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>
    <p class="hint-note">Equity is simulated ${h.assume}; when an opponent bets big, the real number is lower.</p>${tail}`;
}

// Clicking a raise row in the blueprint's mix sets the amount to it (it does not act for you)
$('hint').addEventListener('click', (e) => {
  const row = e.target.closest('.mix-row[data-to]');
  if (row && S && S.waiting === 'you' && !$('raise').hidden && S.legal.raise_min < S.legal.raise_max) setRaise(row.dataset.to);
});

// Range table: pointing at (or tapping) a square reads it out below the grid; opening and closing is remembered
function readCell(e) {
  const cell = e.target.closest && e.target.closest('.range-cell');
  if (cell && chartNow && $('range-line')) $('range-line').innerHTML = rangeLine(chartNow, +cell.dataset.r, +cell.dataset.c);
}
$('hint').addEventListener('pointerover', readCell);
$('hint').addEventListener('click', readCell);
$('hint').addEventListener('toggle', (e) => {
  if (!e.target.classList || !e.target.classList.contains('range')) return;
  rangeOpen = e.target.open;
  localStorage.setItem('poker.range', rangeOpen ? 'open' : 'closed');
}, true);

$('btn-hint').addEventListener('click', () => {
  hintOn = !hintOn;
  localStorage.setItem('poker.hint', hintOn ? 'on' : 'off');
  clearHint();
  showHint();
});

// ---- hand log ----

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
// Narrow screens: the hint and the log are a sheet over the table, opened from the top bar (the stylesheet shows the buttons only there)
function showSide(open) {
  document.body.classList.toggle('side-open', open);
  $('btn-side').setAttribute('aria-expanded', String(open));
  if (open) $('log').scrollTop = $('log').scrollHeight;
}
$('btn-side').addEventListener('click', () => showSide(!document.body.classList.contains('side-open')));
$('btn-side-close').addEventListener('click', () => showSide(false));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') showSide(false); });

// On a wide screen the log shares a fixed-height column with the hint: when the hint grows, the log box gets shorter.
// Keep showing the newest line then, too.
new ResizeObserver(() => { $('log').scrollTop = $('log').scrollHeight; }).observe($('log'));

function logEvent(e) {
  if (e.type === 'hand') {
    $('log').innerHTML = '';
    logLine(e.text, 'head');
    logLine(`Your hole cards ${inlineCards(S.hole)}`, 'me');
  } else if (e.type === 'street') {
    logLine(`${e.name} ${inlineCards(e.board)} Pot ${e.pot}`, 'head');
  } else if (e.type === 'showdown') {
    logLine('Showdown', 'head');
    for (const h of e.hands) logLine(`${S.seats[h.seat].name} ${inlineCards(h.cards)} ${h.made}`, h.seat === HUMAN ? 'me' : '');
  } else {
    logLine(e.text, e.seat === HUMAN ? 'me' : '');
  }
}

// ---- playback ----

/** Which sound goes with this event (none means silence). */
function soundFor(e) {
  if (e.type === 'hand') return 'deal';
  if (e.type === 'action') return e.allin ? 'allin' : e.kind; // fold / check / call / raise
  if (e.type === 'street') return e.cards.length > 1 ? 'flop' : 'turn';
  if (e.type === 'win') return e.winners.some((w) => w.seat === HUMAN) ? 'win' : 'lose';
  return e.type; // blind / showdown / rebuy; a refund has no sound
}

/** What the voice says for this event: only actions are called out. */
function wordFor(e) {
  if (e.type !== 'action') return '';
  if (e.allin) return 'All in';
  if (e.kind === 'raise') return / Bet /.test(` ${e.text} `) ? 'Bet' : 'Raise';
  return { fold: 'Fold', check: 'Check', call: 'Call' }[e.kind] || '';
}

/** Draw one event on the table and add it to the hand log. */
function applyEvent(e) {
  T = e.table;
  logEvent(e);
  sound.play(soundFor(e));
  voice.say(wordFor(e));
  if (e.type === 'hand') {
    resetView();
    view.dealing = true;
  } else if (e.type === 'rebuy') {
    view.said[e.seat] = 'Rebuy';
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
      if (seatEls[w.seat] && seatsOf === games) fly(`+${w.amount}`, center($('pot')), center(seatEls[w.seat].plate)); // the pot is pushed to the winner
    }
    const made = e.winners.map((w) => view.shown[w.seat]?.made).filter(Boolean)[0];
    view.banner.push(made ? `${e.text} (${made})` : e.text);
  }
}

/** Show one reply: play its new events at pace, then let waiting decide the next step. */
async function show(reply) {
  const mine = playing;
  if (!reply.ok) {
    setStatus(reply.error, true);
    return;
  }
  S = reply;
  if (reply.events.length) setStatus(''); // "So-and-so is thinking…" lasts until they act, not until the next card is dealt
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
    setStatus(`${reply.seats[reply.to_act].name} is thinking…`);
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
    setStatus(reply.game_over ? `${reply.result.text}. ${reply.game_over.text}` : `${reply.result.text}.`);
    logLine(reply.result.text, 'result');
    $('btn-next').hidden = reply.waiting !== 'next_hand';
    $('btn-next').innerHTML = `${reply.busted ? `Rebuy ${reply.config.stack} and continue` : 'Next hand'}<kbd>Space</kbd><small class="held-note">paused</small>`;
    hold($('btn-next').matches(':hover'));
    if (reply.busted) setStatus(`${reply.result.text}. You are out of chips; you can rebuy.`);
    scheduleNext();
    if (reply.game_over) {
      // Someone is out of chips: the game ends here. Let you look at the last hand first, then pop up the results
      logLine(reply.game_over.text, 'result');
      $('over').hidden = false;
      await sleep(900);
      if (mine === playing) openSummary(reply.game_over.text, reply.stats);
    }
  }
}

// ---- start, restart, end ----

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
  const reply = call('end'); // the Python side also records "ended"
  if (!reply.ok) return;
  playing += 1; // pauses still waiting will quit by themselves when they wake up
  ended = true;
  S = reply;
  view.acting = null;
  hideActions();
  render();
  setStatus('This game is over.');
  $('over').hidden = false;
  openSummary('Results for this game', reply.stats);
}

const signed = (x, digits = 0) => (x ? `${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(digits)}` : '0');

function openSummary(title, st) {
  const cls = st.net > 0 ? 'up' : st.net < 0 ? 'down' : '';
  const rows = [
    ['Hands', `Played ${st.hands}, won ${st.won}`],
    ['Biggest pot', st.biggest],
    ['Chips', `${st.buyins > 1 ? `${st.buyins} buy-ins, ${st.paid} in total` : st.start} → ${st.now} <span class="${cls}">${signed(st.net)}</span>`],
    ['In big blinds', `${signed(st.net_bb, 1)} bb`],
  ];
  // Who sat where: the characters are only told now
  const rivals = S.seats.slice(1);
  if (rivals.every((seat) => seat.style)) {
    rows.unshift(['Opponents', rivals.map((seat) => `${rivals.length > 1 ? `${seat.name}: ` : ''}${seat.style} <small>(${seat.level})</small>`).join('<br>')]);
  }
  // With too few hands "per 100 hands" means nothing; the Python side only gives this number after 20 hands
  if (st.bb100 !== null) rows.push(['Per 100 hands', `${signed(st.bb100)} bb`]);
  $('summary-title').textContent = title;
  $('summary-body').innerHTML = `<dl class="stats">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>`;
  $('summary').hidden = false;
  $('summary-again').focus();
}

/** The first click only turns the button into "Confirm …?"; it runs only on a second click within three seconds, so a slip does not throw away a hand in progress. */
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
      button.textContent = `Confirm ${label.toLowerCase()}?`;
      timer = setTimeout(disarm, 3000);
    } else {
      disarm();
      run();
    }
  });
}

confirmButton($('btn-restart'), () => { closeSettings(); if (config) newGame(); });
confirmButton($('btn-end'), () => { closeSettings(); endGame(); });
$('btn-again').addEventListener('click', newGame);
$('summary-again').addEventListener('click', newGame);
$('btn-setup').addEventListener('click', openSetup);
$('summary-setup').addEventListener('click', openSetup);
$('btn-stats').addEventListener('click', () => openSummary('Results for this game', call('state').stats));
$('summary-close').addEventListener('click', () => { $('summary').hidden = true; });

// ---- settings (sound, voice, auto-deal, pace, restart / end) and keyboard shortcuts ----

function openSettings() {
  $('settings').hidden = false;
  $('settings-close').focus();
}
function closeSettings() { $('settings').hidden = true; }
$('btn-settings').addEventListener('click', openSettings);
$('settings-close').addEventListener('click', closeSettings);
$('settings').addEventListener('click', (e) => { if (e.target === $('settings')) closeSettings(); }); // a click on the dimmed backdrop

/** A checkbox in Settings: shows the current value and applies a change at once. */
function setting(box, get, set) {
  box.checked = get();
  box.addEventListener('change', () => { set(box.checked); box.checked = get(); });
}

setting($('set-sound'), () => sound.on, (value) => {
  sound.on = value;
  sound.play('call'); // play one sound when turned on, so you know the volume
});
setting($('set-voice'), () => voice.on, (value) => {
  voice.on = value;
  voice.say('Call'); // say one word when turned on, so you hear what it sounds like
});
if (!voice.supported) {
  $('set-voice').disabled = true;
  $('voice-note').textContent = 'This browser has no speech synthesis, so there is no voice here.';
}
setting($('set-auto'), () => autoNext, (value) => {
  autoNext = value;
  localStorage.setItem('poker.auto', value ? 'on' : 'off');
  scheduleNext(); // if we are sitting at the end of a hand: turning it on starts the countdown, turning it off waits for your click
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
  if (!$('settings').hidden) { if (e.key === 'Escape') closeSettings(); return; }
  if (!$('setup').hidden || !$('summary').hidden) return; // do not grab the keyboard while the form or the results are open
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

// ---- game settings ----

const OPTIONS = call('options'); // which opponents can be picked and what the defaults are is up to the Python side
const STACKS = [50, 100, 200];   // starting stack, in big blinds
const BLINDS = [[1, 2], [5, 10], [25, 50]];
const SAVED = 'poker.config.v6'; // v6: a level per opponent replaced picking each opponent by name, so older saved settings are not reused
const LEVELS = OPTIONS.levels;   // the menu: {key, name, about}, easiest first
let draft = null;                // the settings being edited in the form: {counts: {level: how many}, stackBB, blind, rebuy}

function loadConfig() {
  try {
    const saved = JSON.parse(localStorage.getItem(SAVED));
    const ok = saved && Array.isArray(saved.bots) && saved.bots.length >= 1 && saved.bots.length <= OPTIONS.max_bots
      && saved.bots.every((key) => LEVELS.some((lv) => lv.key === key));
    if (ok) return saved;
  } catch { /* if the saved value is broken, use the defaults */ }
  return { ...OPTIONS.defaults };
}

function openSetup() {
  const from = config || loadConfig();
  const blind = BLINDS.findIndex(([sb, bb]) => sb === from.sb && bb === from.bb);
  const stackBB = from.stack / from.bb;
  const counts = Object.fromEntries(LEVELS.map((lv) => [lv.key, from.bots.filter((key) => key === lv.key).length]));
  draft = { counts, stackBB: STACKS.includes(stackBB) ? stackBB : 100, blind: Math.max(blind, 0),
    rebuy: from.rebuy ?? OPTIONS.defaults.rebuy };
  $('setup-error').textContent = '';
  $('setup-cancel').hidden = !S; // no game yet: you can only start, there is no "Cancel"
  $('summary').hidden = true;
  renderSetup();
  $('setup').hidden = false;
}

// Opponents are picked by level only: one row per level with a counter, hardest first. Who they are is drawn by the
// Python side when the game starts.
const total = () => LEVELS.reduce((sum, lv) => sum + draft.counts[lv.key], 0);
function renderSetup() {
  const n = total();
  $('levels').innerHTML = [...LEVELS].reverse().map((lv) => {
    const k = draft.counts[lv.key];
    return `<div class="level${k ? ' on' : ''}">
        <div class="level-text"><b>${lv.name}</b><small>${lv.about}</small></div>
        <div class="stepper">
          <button type="button" data-level="${lv.key}" data-by="-1" aria-label="One ${lv.name} opponent fewer" ${k === 0 ? 'disabled' : ''}>−</button>
          <output aria-label="${lv.name} opponents">${k}</output>
          <button type="button" data-level="${lv.key}" data-by="1" aria-label="One more ${lv.name} opponent" ${n >= OPTIONS.max_bots ? 'disabled' : ''}>+</button>
        </div>
      </div>`;
  }).join('');
  // Every row can go down to zero, so you can move from one level to another in any order; with nobody picked the
  // game just cannot start
  $('setup-sub').textContent = n === 0 ? 'No opponents' : n === 1 ? 'Heads-up' : `${n + 1} players`;
  $('setup-start').textContent = n === 0 ? 'Pick an opponent' : n === 1 ? 'Start heads-up' : `Start with ${n + 1} players`;
  $('setup-start').disabled = n === 0;
  $('rebuy').checked = draft.rebuy;
  const [sb, bb] = BLINDS[draft.blind];
  $('more-now').textContent = `Stack ${draft.stackBB * bb} · Blinds ${sb}/${bb} · Rebuy ${draft.rebuy ? 'on' : 'off'}`;
  $('stack-choices').innerHTML = STACKS.map((x) => `<label><input type="radio" name="stack" value="${x}"
    ${x === draft.stackBB ? 'checked' : ''}>${x * bb} (${x} bb)</label>`).join('');
  $('blind-choices').innerHTML = BLINDS.map(([s, b], i) => `<label><input type="radio" name="blind" value="${i}"
    ${i === draft.blind ? 'checked' : ''}>${s} / ${b}</label>`).join('');
}

$('levels').addEventListener('click', (e) => {
  const button = e.target.closest('button[data-level]');
  if (!button || button.disabled) return;
  const { level, by } = button.dataset;
  const next = draft.counts[level] + Number(by);
  const all = total() + Number(by);
  if (next < 0 || all > OPTIONS.max_bots) return;
  draft.counts[level] = next;
  renderSetup();
  $('levels').querySelector(`button[data-level="${level}"][data-by="${by}"]:not(:disabled)`)?.focus(); // the row was redrawn: keep the keyboard on the same button
});
$('setup-form').addEventListener('change', (e) => {
  if (e.target.name === 'stack') draft.stackBB = Number(e.target.value);
  if (e.target.name === 'blind') draft.blind = Number(e.target.value);
  if (e.target.id === 'rebuy') draft.rebuy = e.target.checked;
  renderSetup();
});
$('setup-cancel').addEventListener('click', () => { $('setup').hidden = true; });
$('setup-form').addEventListener('submit', (e) => {
  e.preventDefault();
  if (total() === 0) return;
  const [sb, bb] = BLINDS[draft.blind];
  const before = config;
  // hardest first, so the seats next to you get the hardest opponents; who they are is still drawn by Python
  const bots = [...LEVELS].reverse().flatMap((lv) => Array(draft.counts[lv.key]).fill(lv.key));
  config = { bots, stack: draft.stackBB * bb, sb, bb, rebuy: draft.rebuy };
  const error = newGame(); // Python checks whether the settings are valid; if not, the reason is written into the form
  if (error) {
    config = before;
    $('setup-error').textContent = error;
  }
});

// For debugging and automated checks: in the console you can call poker.call('state') directly
window.poker = { call, sound, get state() { return S; }, set speed(v) { speed = v; } };

$('loading').hidden = true;
clearHint();
openSetup();
