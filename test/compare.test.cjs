"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {compare, payload} = require("../scripts/compare.cjs");
const source = readFileSync(join(__dirname, "../agents/lstm_imitation.js"), "utf8");

test("reference payload and predictions agree with a copy on matched histories", () => {
  const result = compare(source);
  assert.equal(result.referenceSHA256, "849095846b8b2402e31eed0342b7395dae9bd0f469a3d0f285b1415f7c215fd8");
  assert.equal(result.coefficients, 19882);
  assert.ok(result.identicalExport);
  assert.equal(result.differences, 0);
  assert.equal(result.decisions, 12000);
  assert.equal(result.meanMovementTotalVariation, 0);
  assert.equal(result.movementModeAgreement, 1);
  assert.ok(result.referenceClickSteps > 0 && result.referenceClickSteps <= 12000);
  assert.equal(result.meanClickProbabilityAbsoluteDifference, 0);
});

test("changing just click bias alters only click predictions and the digest", () => {
  const {w} = payload(source);
  w.clickBias += 1;
  const result = compare("const WEIGHTS = " + JSON.stringify(w) + ";");
  assert.equal(result.identicalExport, false);
  assert.equal(result.differences, 1);
  assert.ok(result.meanClickProbabilityAbsoluteDifference > 0);
  assert.equal(result.meanMovementTotalVariation, 0);
  assert.equal(result.movementModeAgreement, 1);
});

test("comparison requires a single, complete and finite JSON payload", () => {
  assert.throws(() => payload(source + source), /one WEIGHTS/);
  assert.throws(() => payload("const WEIGHTS = {};"), /64-unit/);
  const {w} = payload(source);
  w.kernel[0] = null;
  assert.throws(() => payload("const WEIGHTS = " + JSON.stringify(w) + ";"), /Invalid shape/);
});
