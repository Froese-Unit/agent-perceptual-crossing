#!/usr/bin/env node
// Headless trials and action replay. This command never loads code from a trial log.
"use strict";
const fs = require("node:fs");
const {createHash} = require("node:crypto");
const {parseArgs} = require("node:util");
const PCE = require("../src/pce_sim.js");
const help = `Run:    node scripts/trial.cjs [--p1 lstm] [--p2 rule] [--seed 1] [--layout standard] [--legacy]
Replay: node scripts/trial.cjs --replay trial.json [--csv original.csv]
Output: add --out PREFIX to create PREFIX.json and PREFIX.csv (no overwrite).
Agents: lstm, rule, stationary. Layouts: standard, varied. Legacy requires standard.`;

function main() {
  const str = {type: "string"};
  const {values} = parseArgs({options: {
    seed: str, p1: str, p2: str, layout: str, out: str, replay: str, csv: str,
    legacy: {type: "boolean"}, help: {type: "boolean"}
  }});
  if (values.help) return console.log(help);
  let trial;
  if (values.replay !== undefined) {
    if (Object.keys(values).some(key => key !== "replay" && key !== "out" && key !== "csv"))
      throw Error("Replay uses only the recorded settings. Remove simulation options.");
    trial = PCE.replay(JSON.parse(fs.readFileSync(values.replay, "utf8")));
  } else {
    if (values.csv !== undefined) throw Error("--csv checks a recording and requires --replay.");
    require("../src/build.js");
    require("../agents/lstm_imitation.js");
    require("../agents/simple_rule.js");
    require("../agents/template.js");
    const options = new Map([["lstm", PCE.agents[0]], ["rule", PCE.agents[1]], ["stationary", PCE.agents[2]]]);
    function agent(key) {
      if (!options.has(key)) throw Error("Unknown agent " + key + ". Choose lstm, rule or stationary.");
      return options.get(key);
    }
    if (values.seed !== undefined && !/^\d+$/.test(values.seed)) throw Error("Seed must be an integer.");
    const seed = Number(values.seed ?? 1);
    if ((seed >>> 0) !== seed) throw Error("Use a seed from 0 to 4294967295.");
    const p1 = values.p1 ?? "lstm", p2 = values.p2 ?? "rule";
    trial = new PCE.Trial(agent(p1), agent(p2), seed,
      {layout: values.layout, legacy: values.legacy}).run();
    trial.metadata = {build: globalThis.PCE_BUILD, agents: [p1,p2], keyboardSide: -1};
  }
  const csv = trial.csv();
  if (values.csv !== undefined && !fs.readFileSync(values.csv).equals(Buffer.from(csv, "utf8")))
    throw Error("CSV does not match the replay. Check the trial and line endings.");
  if (values.out !== undefined) {
    const prefix = values.out;
    if (!prefix || [".json", ".csv"].some(ext => fs.existsSync(prefix + ext)))
      throw Error("Choose a new output prefix. Existing files will not be replaced.");
    fs.writeFileSync(prefix + ".json", JSON.stringify(trial.log()), {flag:"wx"});
    fs.writeFileSync(prefix + ".csv", csv, {flag:"wx"});
  }
  console.log(JSON.stringify({
    simulation: true, keyboardSide: trial.metadata?.keyboardSide ?? null,
    csvVerified: values.csv !== undefined, replay: values.replay !== undefined, seed: trial.seed, layout: trial.layout, legacy: trial.legacy,
    labels: trial.labels, clicks: trial.click, episodes: [trial.contacts(0), trial.contacts(1)],
    csvSHA256: createHash("sha256").update(csv).digest("hex")
  }, null, 2));
}
try { main(); }
catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
