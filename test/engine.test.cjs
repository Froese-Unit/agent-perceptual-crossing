"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const P = require("../src/pce_sim.js");

// Move a prescribed distance per decision until a given step. No privileged state.
function walk(move, steps, clicks = []) {
  return { label: "Walk", factory() {
    let n = 0;
    return () => ({ move: ++n <= steps ? move : 0, click: clicks.includes(n) });
  }};
}
const idle = walk(0, 0);
const data = t => t.csv().trimEnd().split("\n").slice(1).map(line => line.split(",").map(Number));
const copy = x => JSON.parse(JSON.stringify(x));
const run = (p0, p1) => new P.Trial(p0, p1, 166).run(); // fixed objects at 128 and 428

test("ring edges, seam and direction", () => {
  assert.equal(P.wrap(-1201), 599);
  assert.equal(P.wrap(1201), 1);
  assert.equal(P.signedDistance(595, 5), 10);
  assert.equal(P.signedDistance(5, 595), -10);
  assert.equal(P.signedDistance(0, 300), -300);
  for (const x of [0, 128, 599]) for (const sign of [-1, 1]) {
    assert.equal(P.touching(x, x + sign * 20), true);
    assert.equal(P.touching(x, x + sign * 20.000001), false);
  }
});

test("equal journeys ending at a contact boundary yield the same buzz and target", () => {
  const t = run(walk(3, 36, [45]), walk(6, 18, [45]));
  assert.deepEqual(t.object, [128, 428]);
  assert.deepEqual(t.pos, [108, 408]);
  for (const c of t.click) {
    assert.equal(c.t, 0.898);
    assert.equal(c.target, "object");
    assert.equal(c.atPress, true);
    assert.equal(c.ambiguous, false);
  }
  assert.deepEqual(t.mask, [4, 4]);
});

test("inclusive edges survive fractional commands and intermediate phases", () => {
  const t = run(walk(2.7, 40, [100]), walk(1.2, 90, [100]));
  for (const p of [0, 1]) {
    assert.ok(Math.abs(t.pos[p] - (108 + p * 300)) < 1e-9);
    assert.equal(t.click[p].target, "object");
  }
  // Halfway through a command: 13.5 x 8 = 108.
  const through = run(walk(8, 14), idle);
  assert.equal(through.record.pos[0][144], 108);
  assert.equal(through.record.mask[0][143], 0);
  assert.equal(through.record.mask[0][144], P.CONTACT.object);
});

test("independent fixed-point calculation for an entire high-speed crossing trial", () => {
  const t = run(walk(20, 3000, [1]), walk(-50, 3000, [3000]));
  assert.equal(t.csv().split("\n")[0],
    "index,timestamp,static_object_0,static_object_1,motor_0_vibrate_software,motor_1_vibrate_software," +
    "pos0,button0,shadow_delta0,pos1,button1,shadow_delta1");
  const rows = data(t);
  assert.equal(rows.length, 30000);
  assert.equal(t.t, 60);
  assert.equal(t.done, true);
  assert.equal(t.history.t.length, 3000);
  assert.deepEqual(t.decisions.map(a => a.length), [3000, 3000]);
  const observed = [[], []];
  // At the movement cap each sample advances 15 sixteenths of a unit.
  for (const [i, row] of rows.entries()) {
    const distance = 15 * Math.max(0, i - 9);
    const position = [distance, 4800 - distance].map(x => (x - 9600 * Math.floor(x / 9600)) / 16);
    assert.deepEqual(row.slice(0, 4), [i, i / 500, 128, 428]);
    assert.equal(row.length, 12);
    for (let p = 0; p < 2; p++) {
      const x = position[p], y = position[1-p];
      const near = z => {
        const d = Math.abs(x-z) % 600;
        return Math.min(d, 600-d) <= 20;
      };
      const mask = Number(near(y)) + 2 * near(y+150) + 4 * near(128 + p*300);
      const on = Number(mask !== 0);
      observed[p].push(on);
      assert.equal(t.record.pos[p][i], x);
      assert.equal(t.record.mask[p][i], mask);
      assert.equal(row[4+p], on);
      assert.equal(row[6+3*p], (Math.round(x/0.46875) % 1280) * 0.46875);
      assert.equal(row[7+3*p], Number(p === 0 ? i >= 9 && i < 19 : i === 29999));
      assert.equal(row[8+3*p], 150);
      if (i % 10 === 9) {
        const d = t.decisions[p][(i-9)/10];
        assert.equal(d.i, i);
        assert.equal(d.requestedMove, p === 0 ? 20 : -50);
        assert.equal(d.move, p === 0 ? 9.375 : -9.375);
        assert.equal(d.moved, i === 9 ? 0 : d.move);
        const count = observed[p].slice(Math.max(0, i-10), i).reduce((a,b) => a+b, 0);
        assert.equal(d.buzz, count / 10);
      }
    }
  }
  assert.deepEqual(t.click.map(c => c.i), [9, 29999]);
  t.step();
  assert.equal(t.i, 30000);
});

test("held button, repeat press, and no click", () => {
  const t = run(walk(0, 0, [3, 4, 8]), idle);
  const button = t.record.button[0];
  assert.equal(button.reduce((a,b) => a+b, 0), 30);
  assert.equal(t.click[0].i, 29);
  assert.equal(t.click[0].target, "nothing");
  assert.equal(t.click[0].lagMs, null);
  assert.equal(t.click[1], null);
});

test("500 ms grace is inclusive, and a 30 ms silent gap splits episodes", () => {
  // Independent boundary fixture. Place the players together only at listed samples.
  const t = new P.Trial(idle, idle, 166);
  const sample = (i, x) => { t.i = i; t.t = i/500; t.pos = [0, x]; t.sense(0); };
  sample(0, 0);
  sample(14, 0);
  assert.equal(t.contacts(0).n, 0);
  sample(15, 0);
  assert.equal(t.contacts(0).n, 1);
  sample(30, 0);
  assert.equal(t.episodes[0].length, 1);
  sample(46, 0);
  assert.equal(t.episodes[0].length, 2);
  for (const dt of [249, 250, 251]) {
    sample(46+dt, 300);
    const c = t.clickRecord(0);
    assert.equal(c.grace, dt <= 250);
    assert.equal(c.lagMs, dt <= 250 ? dt*2 : null);
    assert.equal(c.target, dt <= 250 ? "partner" : "nothing");
    assert.equal(c.pressMask, 0);
  }
});

test("mixed episodes retain their sources and simultaneous contacts are flagged", () => {
  const t = run(walk(5, 25, [45]), walk(-5, 35, [45]));
  assert.deepEqual(t.pos, [125, 125]);
  assert.deepEqual(t.click[0].sources, ["partner", "object"]);
  assert.equal(t.click[0].ambiguous, true);
  assert.equal(t.click[0].mask, 5);
  assert.deepEqual(t.contacts(0), { n: 1, partner: 0, shadow: 0, object: 0, mixed: 1 });
  assert.equal(t.episodes[0][0].mask, 5);
});

test("log preserves unrounded positions and distinguishes a new contact from input", () => {
  const t = run(walk(5.0005, 3000, [57]), idle);
  const c = t.click[0], log = copy(t.log());
  assert.equal(c.i, 569);
  assert.equal(c.inputBuzz, 0);
  assert.equal(c.inputMask, 0);
  assert.equal(c.newContact, true);
  assert.equal(c.pressMask, 1);
  assert.equal(log.decisions[0][57].buzz, 1);
  assert.equal(log.record.pos[0][569], c.pos);
  assert.ok(300 - c.pos < 20);
  assert.ok(300 - data(t)[569][6] > 20);
  assert.deepEqual(P.replay(log).click, t.click);
});

test("varied starts have no initial contact and preserve the standard object's placement", () => {
  const starts = new Set();
  for (let seed = 0; seed < 100; seed++) {
    const t = new P.Trial(idle, idle, seed, { layout: "varied" });
    const standard = new P.Trial(idle, idle, seed);
    assert.deepEqual(standard.start, [0, 300]);
    assert.deepEqual(t.object, standard.object);
    assert.deepEqual(t.seeds, standard.seeds);
    assert.notEqual(t.pos[1], 300);
    starts.add(t.pos[1]);
    t.step();
    assert.deepEqual(t.mask, [0, 0]);
  }
  assert.ok(starts.size > 50);
  assert.throws(() => new P.Trial(idle, idle, 1, { layout: "varied", legacy: true }), /layout/);
  assert.throws(() => new P.Trial(idle, idle, 1, { layout: "typo" }), /layout/);
});

test("different streams for each role and purpose, and bounded seeds", () => {
  for (const seed of [0, 1, 4294967295]) {
    const s = new P.Trial(idle, idle, seed).seeds;
    assert.equal(new Set([s.layout, ...s.move, ...s.click]).size, 5);
  }
  for (const seed of [-1, 0.1, 4294967296, NaN, Infinity, "1"]) {
    assert.throws(() => new P.Trial(idle, idle, seed), /seed/);
  }
  assert.notEqual(P.random(0)(), P.random(1)());
  assert.equal(P.random(0, { legacy: true })(), P.random(1)());
  assert.notEqual(new P.Trial(idle, idle, 1).seeds.move[1], new P.Trial(idle, idle, 1001).seeds.move[0]);
});

test("action replay needs no agent and rejects inconsistent evidence", () => {
  const t = new P.Trial(walk(10, 70, [52]), idle, 7, { layout: "varied" });
  assert.throws(() => t.log(), /finish/);
  const reverse = obj => Object.fromEntries(Object.entries(obj).reverse());
  const log = reverse(copy(t.run().log({ controller: "example" })));
  log.record = reverse(log.record);
  log.decisions[0][0] = reverse(log.decisions[0][0]);
  const replayed = P.replay(log);
  assert.equal(replayed.csv(), t.csv());
  assert.deepEqual(replayed.log(), log);
  assert.equal(P.replay(t.log(null)).log().metadata, null);
  for (const [obj, field, value] of [
    [log, "version", "unknown"], [log.seeds.move, 0, -1], [log.start, 1, 300],
    [log.decisions[0][0], "requestedMove", 1], [log.decisions[0][1], "buzz", 0.05],
    [log.record.mask[1], 43, 8], [log.click[0], "target", "invalid"]
  ]) {
    const old = obj[field];
    obj[field] = value;
    assert.throws(() => P.replay(log), /replay/);
    obj[field] = old;
  }
  assert.equal(t.decisions[0][0].requestedMove, 10);
  log.decisions[1].pop();
  assert.throws(() => P.replay(log), /complete/);
});
