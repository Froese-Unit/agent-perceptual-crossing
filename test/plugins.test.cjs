"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const P = require("../src/pce_sim.js");
require("../agents/lstm_imitation.js");
require("../agents/simple_rule.js");
require("../agents/template.js");

const digest = t => createHash("sha256").update(t.csv()).digest("hex");
const pair = (a, b) => new P.Trial(a, b, 7).run();

test("three examples, nine ordered pairings, same-seed replay", () => {
  assert.equal(P.agents.length, 3);
  assert.equal(new Set(P.agents.map(a => a.label)).size, 3);
  for (const a of P.agents) for (const b of P.agents) {
    const t = pair(a, b), replay = pair(a, b);
    const id = a.label + " against " + b.label;
    assert.ok(t.done && t.t === 60 && t.i === 30000, id);
    for (const positions of t.record.pos) {
      assert.ok(positions.every(x => Number.isFinite(x) && x >= 0 && x < P.RING), id);
    }
    assert.equal(digest(t), digest(replay), id);
    assert.deepEqual(t.click, replay.click, id);
  }
});

test("factory memory resets per side and trial, inputs reflect clipped moves and contact fractions", () => {
  const calls = [];
  const probe = { label: "probe", factory(seed, options) {
    const sign = calls.length % 2 ? -1 : 1;
    const state = { seed, clickSeed: options.clickSeed, decisions: 0 };
    calls.push(state);
    return function step(moved, buzz) {
      assert.equal(arguments.length, 2);
      assert.ok(buzz >= 0 && buzz <= 1 && Number.isInteger(10 * buzz));
      assert.equal(moved, state.decisions ? sign * 9.375 : 0);
      return { move: sign * 30, click: ++state.decisions === 2 };
    };
  }};
  pair(probe, probe);
  pair(probe, probe);
  assert.ok(calls.every(c => c.decisions === 3000));
  assert.equal(new Set(calls.slice(0, 2).flatMap(c => [c.seed, c.clickSeed])).size, 4);
  assert.deepEqual(calls.slice(0, 2), calls.slice(2));
});

test("legacy and single-argument LSTM factories retain the original zero-seed alias and shared stream", () => {
  const model = P.agents.find(a => a.label === "LSTM (imitation)");
  const original = model.factory(1);
  const zero = model.factory(0);
  const legacy = model.factory(0, { legacy: true, clickSeed: 987 });
  const partial = model.factory(0, { legacy: false });
  for (let i = 0; i < 200; i++) {
    const moved = (i % 7 - 3) * P.TICK, buzz = (i % 11) / 10;
    const expected = original(moved, buzz);
    for (const step of [zero, legacy, partial]) assert.deepEqual(step(moved, buzz), expected);
  }
});

test("registration rejects duplicate names and malformed factories", () => {
  const n = P.agents.length;
  assert.throws(() => P.addAgent(P.agents[0].label, () => {}), /PCE.addAgent/);
  assert.throws(() => P.addAgent("", () => {}), /PCE.addAgent/);
  assert.throws(() => P.addAgent("broken", null), /PCE.addAgent/);
  assert.equal(P.agents.length, n);
});

test("invalid factories and step results identify the failing agent", () => {
  const check = factory => assert.throws(() => {
    const t = new P.Trial({ label: "broken", factory }, P.agents[2], 5);
    for (let i = 0; i < P.SUBSTEPS; i++) t.step();
  }, /broken/);
  check(() => { throw new Error("failed to initialize"); });
  check(() => null);
  check(async () => () => ({ move: 1, click: false }));
  check(() => () => { throw new Error("failed to decide"); });
  for (const answer of [
    undefined, null, [], "left", {}, Promise.resolve({ move: 0, click: false }),
    { move: "2", click: true }, { move: Infinity, click: false }, { move: NaN, click: false },
    { move: 1, clik: true }, { move: 0, click: "false" }, { move: 0, click: 1 }
  ]) check(() => () => answer);
});

test("sampling uses stable softmax and never chooses masked or underflowed classes", () => {
  const logits = new Float64Array([-Infinity, 1000 + Math.log(3), 1000, -Infinity]);
  for (const draw of [0, 0.7]) assert.equal(P.sample(logits, () => draw), 1);
  for (const draw of [0.8, 1 - Number.EPSILON]) assert.equal(P.sample(logits, () => draw), 2);
  assert.equal(P.sample([-1000, 1000], () => 0), 1);
  assert.equal(P.sample([-Infinity, 0], () => 0), 1);
});

test("invalid scores and random number sources fail clearly", () => {
  for (const scores of [null, "12", [], [NaN], [-Infinity, -Infinity], [0, Infinity], [0, "1"], [[1]]]) {
    assert.throws(() => P.sample(scores, () => 0.5), /PCE.sample/);
  }
  for (const random of [null, 1, () => NaN, () => -1, () => 1, () => "0.2"]) {
    assert.throws(() => P.sample([0, 1], random), /PCE.sample/);
  }
});

// Two inputs, one unit and two move classes. No learned weights needed.
const weights = () => ({
  kernel: new Float32Array(8), recurrent: [0, 0, 0, 0], bias: [0, 0, 0, 0],
  moveKernel: [0, 0], moveBias: [0, 0], clickKernel: [0], clickBias: 0
});

test("weights are captured once and an optional click head is all-or-nothing", () => {
  const w = weights(), net = P.lstm(w);
  w.moveBias[0] = 3;
  assert.deepEqual(net([0, 0]), { moveLogits: new Float64Array(2), clickChance: 0.5 });
  delete w.clickKernel;
  assert.throws(() => P.lstm(w), /clickKernel/);
  delete w.clickBias;
  assert.equal(P.lstm(w)(new Float32Array(2)).clickChance, 0);
});

test("LSTM refuses malformed, nonfinite and mismatched inputs and weights", () => {
  for (const patch of [
    { kernel: [] }, { bias: [0] }, { recurrent: [0] }, { kernel: [0, 1] },
    { moveKernel: [NaN, 1] }, { moveBias: [] }, { moveBias: [0] }, { clickKernel: [] },
    { clickKernel: [1, 2] }, { clickBias: undefined }, { clickBias: NaN }, { clickKernel: [Infinity] }
  ]) assert.throws(() => P.lstm({ ...weights(), ...patch }), /PCE.lstm/);
  const net = P.lstm(weights());
  for (const inputs of [null, [], [0], [0, 0, 0], ["0", 1], [Infinity, 0], [0, NaN]]) {
    assert.throws(() => net(inputs), /inputs/);
  }
  const huge = weights();
  huge.kernel = Float64Array.from(huge.kernel);
  huge.kernel[0] = Number.MAX_VALUE;
  assert.throws(() => P.lstm(huge)([2, 0]), /overflow/);
});

test("strict plug-ins never share a receiver for factories or decisions", () => {
  const probe = {label: "Probe", factory() {
    assert.equal(this, undefined);
    return function () {
      assert.equal(this, undefined);
      return {move: 0, click: false};
    };
  }};
  const trial = new P.Trial(probe, probe, 1);
  for (let i = 0; i < 20; i++) trial.step();
});
