"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const { challenge, pair } = require("../scripts/challenge.cjs");

test("An open-loop partner cannot respond to reversing the probe", () => {
  const fixed = { label: "Constant velocity", factory: () => () => ({ move: 2, click: false }) };
  assert.deepEqual(pair(fixed, 1), { pathChanged: false, feedbackChanged: false });
});

test("Seed 1 reproduces each baseline and reversing the probe changes its input", () => {
  const result = challenge(["--seeds", "1"]);
  assert.equal(result.pairs.length, 2);
  for (const row of result.pairs) {
    assert.equal(row.exactReplays, 1);
    assert.equal(row.pathChanged, 1);
    assert.equal(row.feedbackChanged, 1);
  }
  assert.ok(!("blind" in result));
});

test("The timed blind press depends on the layout and the scoring window", () => {
  const { blind } = challenge(["--blind", "--seeds", "9"]);
  assert.deepEqual(blind, [
    { layout: "standard", trials: 9, partnerAtPress: 9, partnerTarget: 9, gracePartnerTarget: 0 },
    { layout: "varied", trials: 9, partnerAtPress: 3, partnerTarget: 4, gracePartnerTarget: 1 },
  ]);
});

test("Reject missing or invalid seed counts and unknown flags", () => {
  for (const count of ["-1", "0", "1.5", "51", "1e2", "x"]) {
    assert.throws(() => challenge(["--seeds", count]), /--seeds/);
  }
  assert.throws(() => challenge(["--seeds"]), /--seeds/);
  assert.throws(() => challenge(["--typo"]), /--seeds/);
});
