"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const P = require("../src/pce_sim.js");

const copy = x => JSON.parse(JSON.stringify(x));

test("legacy mode preserves historical simulation, streams, and CSV bytes", () => {
  require("../agents/lstm_imitation.js");
  const agent = P.agents.find(a => a.label === "LSTM (imitation)");
  const t = new P.Trial(agent, agent, 1, { legacy: true }).run();
  assert.deepEqual(t.seeds, { layout: 12346, move: [1001, 2001], click: [1001, 2001] });
  assert.equal(createHash("sha256").update(t.csv()).digest("hex"),
    "f2673e1fdf63ff55bc515bd1dd14a40f7908d59d8799dfb722ba61151c1877a2");
  assert.equal(P.replay(copy(t.log())).csv(), t.csv());
});
