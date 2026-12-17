// No third-party agent or checkpoint is loaded. This test also produces the
// traces consumed by scripts/check_model.py, in memory only.
"use strict";
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { readFileSync } = require("node:fs");
const PCE = require("../src/pce_sim.js");
const plugin = require.resolve("../agents/lstm_imitation.js");
require(plugin);
const model = PCE.agents.find(a => a.label === "LSTM (imitation)");
assert.ok(model, "Built-in LSTM is missing");
const raw = readFileSync(plugin, "utf8").match(/const\s+WEIGHTS\s*=\s*(\{[^;]+\})\s*;/);
assert.ok(raw, "Expected embedded JSON weights");
const weights = JSON.parse(raw[1]);

// Seed-1 actions from the original simulator, per side. Each row is
// [integer movement in encoder ticks, click as 0 or 1], serialized as JSON.
const originalHashes = [
  "07b362a48d363660169a4165c776fd9674d5667e99de0c5c2bc526e328c34c0b",
  "b201fb3e4dbef9c40f3d15e3c590a7c33b7df3e492534730aa4730a9ee5cbeba",
];

function grid() {
  // 41 and 11 are coprime. Cycle through all input combinations in one
  // sequence, to stress the recurrent state as well as the input scaling.
  const net = PCE.lstm(weights);
  return Array.from({ length: 41 * 11 }, (_, j) => {
    const moved = ((j % 41) - 20) * 0.46875;
    const buzz = (j % 11) / 10;
    const { moveLogits, clickChance } = net([moved / 2.5, buzz]);
    return { moved, buzz, logits: Array.from(moveLogits), chance: clickChance };
  });
}

function trace(legacy) {
  const sides = [];
  const probe = {
    label: model.label,
    factory(seed, options) {
      const side = { seed, clickSeed: legacy ? null : options.clickSeed, rows: [] };
      sides.push(side);
      const step = model.factory(seed, options);
      const net = PCE.lstm(weights);
      return (moved, buzz) => {
        const { moveLogits, clickChance } = net([moved / 2.5, buzz]);
        const action = step(moved, buzz);
        side.rows.push({ moved, buzz, logits: Array.from(moveLogits), chance: clickChance, ...action });
        return action;
      };
    },
  };
  new PCE.Trial(probe, probe, 1, { legacy }).run();
  assert.equal(sides.length, 2);
  assert.notEqual(sides[0].seed, sides[1].seed);
  for (const [p, { seed, clickSeed, rows }] of sides.entries()) {
    assert.equal(rows.length, 3000);
    assert.ok(rows.filter(r => r.click).length <= 1);
    // A fresh instance must reproduce a side without the other side present.
    const replay = legacy ? model.factory(seed) : model.factory(seed, { legacy, clickSeed });
    for (const row of rows) {
      assert.deepEqual(replay(row.moved, row.buzz), { move: row.move, click: row.click });
    }
    if (legacy) {
      const actions = rows.map(r => [r.move / 0.46875, Number(r.click)]);
      const hash = createHash("sha256").update(JSON.stringify(actions)).digest("hex");
      assert.equal(hash, originalHashes[p], "Legacy trajectory changed for side " + p);
    }
  }
  if (!legacy) {
    const seeds = sides.flatMap(s => [s.seed, s.clickSeed]);
    assert.ok(seeds.every(Number.isInteger));
    assert.equal(new Set(seeds).size, 4, "Expected distinct move and click streams");
  }
  return sides;
}

if (require.main === module && process.argv[2] === "--trace") {
  process.stdout.write(JSON.stringify({ weights, grid: grid(), legacy: trace(true), current: trace(false) }));
} else {
  const test = require("node:test");
  test("Each input pair produces 41 finite move scores and a valid click probability", () => {
    const rows = grid();
    assert.equal(new Set(rows.map(r => r.moved + "," + r.buzz)).size, 451);
    for (const { logits, chance } of rows) {
      assert.equal(logits.length, 41);
      assert.ok(logits.every(Number.isFinite));
      assert.ok(Number.isFinite(chance) && chance >= 0 && chance <= 1);
    }
  });
  test("Changing only the click stream preserves movement under identical sensory inputs", () => {
    const a = model.factory(1, { legacy: false, clickSeed: 0 });
    const b = model.factory(1, { legacy: false, clickSeed: 1 });
    let distinctClicks = false;
    for (let j = 0; j < 500; j++) {
      const x = a(0, 1), y = b(0, 1);
      assert.equal(x.move, y.move);
      if (x.click !== y.click) distinctClicks = true;
    }
    assert.ok(distinctClicks, "The two example streams should produce different click times");
  });
  test("Legacy LSTM reproduces both original 3,000-action sequences", () => { trace(true); });
  test("Current LSTM independently replays each side and splits random streams", () => { trace(false); });
}
