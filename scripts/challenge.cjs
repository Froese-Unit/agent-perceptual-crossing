// Paired software demonstration. All trials and action replays stay in memory.
"use strict";
const { isDeepStrictEqual } = require("node:util");
const PCE = require("../src/pce_sim.js");
require("../agents/simple_rule.js");
require("../agents/lstm_imitation.js");

const usage = "node scripts/challenge.cjs [--seeds N] [--blind]   (N = 1 to 50, default 3)";

function sweep(direction, press = false) {
  return {
    label: "Blind sweep",
    factory() {
      let step = 0;
      return () => ({ move: direction * PCE.MAX_MOVE, click: press && ++step === 33 });
    },
  };
}

// Play back only what the partner DID. Reusing its old sensations would
// bypass the contact dynamics that we are trying to measure.
function playback(decisions) {
  return {
    label: "Recorded partner",
    factory() {
      let j = 0;
      return () => {
        const { move, click } = decisions[j++];
        return { move, click };
      };
    },
  };
}

function pair(partner, seed) {
  const run = (direction, player) => new PCE.Trial(sweep(direction), player, seed).run();
  const live = run(1, partner);
  const tape = playback(live.decisions[1]);
  const matched = run(1, tape);
  if (!isDeepStrictEqual(live.record, matched.record) || !isDeepStrictEqual(live.decisions, matched.decisions)) {
    throw new Error("Baseline replay mismatch for " + partner.label + " at seed " + seed);
  }
  // Against the same reversed probe, does the partner change its path?
  // Does anything change in what the probe could actually sense?
  const reversed = run(-1, partner);
  const replay = run(-1, tape);
  return {
    pathChanged: !isDeepStrictEqual(reversed.record.pos[1], replay.record.pos[1]),
    feedbackChanged: reversed.decisions[0].some((d, j) => d.buzz !== replay.decisions[0][j].buzz),
  };
}

function blindCounts(layout, n) {
  const still = { label: "Stationary", factory: () => () => ({ move: 0, click: false }) };
  const result = { layout, trials: n, partnerAtPress: 0, partnerTarget: 0, gracePartnerTarget: 0 };
  for (let seed = 1; seed <= n; seed++) {
    const press = new PCE.Trial(sweep(1, true), still, seed, { layout }).run().click[0];
    if (press.pressMask & PCE.CONTACT.partner) result.partnerAtPress++;
    if (press.target === "partner") {
      result.partnerTarget++;
      if (press.grace) result.gracePartnerTarget++;
    }
  }
  return result;
}

function challenge(args) {
  let n = 3, blind = false;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--blind") blind = true;
    else if (args[i] === "--seeds" && /^[1-9][0-9]?$/.test(args[i + 1]) && Number(args[i + 1]) <= 50) {
      n = Number(args[++i]);
    } else throw new Error(usage);
  }
  const pairs = ["Simple rule", "LSTM (imitation)"].map(label => {
    const partner = PCE.agents.find(agent => agent.label === label);
    if (!partner) throw new Error("Missing bundled agent " + label);
    const rows = Array.from({ length: n }, (_, i) => pair(partner, i + 1));
    return { partner: label, exactReplays: rows.length,
      pathChanged: rows.filter(r => r.pathChanged).length,
      feedbackChanged: rows.filter(r => r.feedbackChanged).length };
  });
  const report = { firstSeed: 1, lastSeed: n, pairs };
  if (blind) report.blind = ["standard", "varied"].map(layout => blindCounts(layout, n));
  return report;
}

if (require.main === module) {
  const args = process.argv.slice(2);
  try {
    console.log(args.includes("--help") ? usage : JSON.stringify(challenge(args), null, 2));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
module.exports = { challenge, pair };
