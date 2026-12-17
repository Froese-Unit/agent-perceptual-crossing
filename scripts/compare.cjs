// Compare a local export with the bundled reference on identical input histories.
// Never evaluate a model file as JavaScript. Only its literal JSON weights are read.
"use strict";
const fs = require("node:fs");
const {join} = require("node:path");
const {createHash} = require("node:crypto");
const P = require("../src/pce_sim.js");
const bundledPath = join(__dirname, "../agents/lstm_imitation.js");
require(bundledPath);

const shapes = {kernel:512, recurrent:16384, bias:256, moveKernel:2624,
  moveBias:41, clickKernel:64, clickBias:1};

function payload(source) {
  const match = source.match(/\bconst\s+WEIGHTS\s*=\s*(\{[^;]*\})\s*;/g);
  if (!match || match.length !== 1) throw Error("Expected one WEIGHTS declaration containing JSON.");
  const text = match[0];
  const w = JSON.parse(text.slice(text.indexOf("{"), text.lastIndexOf("}") + 1));
  const values = [];
  if (Object.keys(w).length !== Object.keys(shapes).length) throw Error("Expected a 64-unit model with both heads.");
  for (const [field, n] of Object.entries(shapes)) {
    const a = field === "clickBias" ? [w[field]] : w[field];
    if (!Array.isArray(a) || a.length !== n || !a.every(Number.isFinite)) throw Error("Invalid shape or values for " + field);
    values.push(...a);
  }
  const bytes = Buffer.alloc(values.length * 8);
  values.forEach((v, i) => bytes.writeDoubleLE(v, i * 8));
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  return {w, values, sha256};
}

function probabilities(logits) {
  const max = Math.max(...logits);
  const e = logits.map(x => Math.exp(x - max));
  const sum = e.reduce((total, v) => total + v, 0);
  return e.map(x => x / sum);
}

function compare(source) {
  const a = payload(fs.readFileSync(bundledPath, "utf8")), b = payload(source);
  const differences = a.values.filter((v, i) => !Object.is(v, b.values[i])).length;
  let n = 0, movementTV = 0, clickAbs = 0, eligible = 0, sameMode = 0;
  const reference = P.agents.find(agent => agent.label === "LSTM (imitation)");
  for (const legacy of [false, true]) {
    const trial = new P.Trial(reference, reference, 1, {legacy}).run();
    for (const decisions of trial.decisions) {
      const expected = P.lstm(a.w), candidate = P.lstm(b.w);
      let clicked = false;
      for (const d of decisions) {
        const inputs = [d.moved / 2.5, d.buzz];
        const x = expected(inputs), y = candidate(inputs);
        const p = probabilities(x.moveLogits), q = probabilities(y.moveLogits);
        movementTV += p.reduce((sum, v, j) => sum + Math.abs(v - q[j]), 0) / 2;
        sameMode += Number(p.indexOf(Math.max(...p)) === q.indexOf(Math.max(...q)));
        n++;
        if (!clicked) {
          clickAbs += Math.abs(x.clickChance - y.clickChance);
          eligible++;
          clicked = d.click;
        }
      }
    }
  }
  return {
    referenceSHA256: a.sha256, candidateSHA256: b.sha256,
    identicalExport: a.sha256 === b.sha256, coefficients: a.values.length, differences,
    seed: 1, modes: ["current", "legacy"], decisions: n,
    meanMovementTotalVariation: movementTV / n, movementModeAgreement: sameMode / n,
    referenceClickSteps: eligible, meanClickProbabilityAbsoluteDifference: clickAbs / eligible
  };
}

if (require.main === module) {
  try {
    if (process.argv.length !== 3) throw Error("Usage: node scripts/compare.cjs agents/my_lstm.js");
    console.log(JSON.stringify(compare(fs.readFileSync(process.argv[2], "utf8")), null, 2));
  } catch (e) {
    console.error(e.message);
    process.exitCode = 1;
  }
}
module.exports = {compare, payload};
