// Perceptual crossing experiment (PCE): the world, one trial, the agent registry and the LSTM maths.
// No drawing and no DOM here, so the same file runs in the browser and in Node (tests).
(function (root) {
  "use strict";

  // ---- constants (positions and moves are in ring units; the ring is 600 units around)
  const RING = 600;
  const WIDTH = 20;              // avatar, shadow and fixed object are all 20 units wide
  const SHADOW_OFFSET = 150;     // a shadow copies its owner's movement, 150 units ahead
  const START = [0, 300];        // the players start on opposite sides
  const TRIAL_SECONDS = 60;
  const STEP_SECONDS = 0.02;     // an agent is asked once per step (20 ms)
  const SUBSTEPS = 10;           // the world moves 10 times per step, so fast avatars cannot jump over each other
  const SUBSTEPS_PER_SECOND = 500;   // = SUBSTEPS / STEP_SECONDS
  const SUBSTEP_SECONDS = 0.002;
  const TOTAL_SUBSTEPS = TRIAL_SECONDS * SUBSTEPS_PER_SECOND;
  const TICK = 0.46875;          // one encoder tick of the real device, in ring units
  const MAX_MOVE = 20 * TICK;    // the device cannot move further than 20 ticks in one step
  const MIN_CONTACT = 15;        // substeps (30 ms): see sense() and contacts()
  const CLICK_WINDOW = 250;      // substeps (0.5 s): a click is "on" whatever was touched within this window
  const CSV_HEADER = "index,timestamp,static_object_0,static_object_1,motor_0_vibrate_software,motor_1_vibrate_software,"
    + "pos0,button0,shadow_delta0,pos1,button1,shadow_delta1";

  // ---- ring geometry
  const wrap = (x) => ((x % RING) + RING) % RING;
  const signedDistance = (a, b) => wrap(b - a + RING / 2) - RING / 2;   // shortest way from a to b, + = forward
  // Include exact edge contacts. Absorb round-off accumulated on a 60 s
  // journey without rounding positions to device ticks before sensing.
  const EDGE_TOLERANCE = 1e-9;
  const touching = (a, b) => Math.abs(signedDistance(a, b)) <= WIDTH + EDGE_TOLERANCE;
  const legacyTouching = (a, b) => Math.abs(signedDistance(a, b)) <= WIDTH;
  const CONTACT = Object.freeze({ partner: 1, shadow: 2, object: 4 });
  const sources = mask => Object.keys(CONTACT).filter(key => mask & CONTACT[key]);
  const mixed = mask => Boolean(mask & (mask - 1));
  const LOG_VERSION = "pce-trial/1";

  // Seeded random numbers in [0, 1) (mulberry32), so a trial can be repeated exactly.
  function random(seed, { legacy = false } = {}) {
    let s = seed >>> 0;
    if (legacy && !s) s = 1;
    return function () {
      let t = s = (s + 0x6d2b79f5) >>> 0;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Mix the trial ID, then the stream ID. This avoids reusing one side's
  // movement seed on the other side after a fixed number of trials.
  function mix32(n) {
    n = Math.imul(n ^ (n >>> 16), 0x85ebca6b);
    n = Math.imul(n ^ (n >>> 13), 0xc2b2ae35);
    return (n ^ (n >>> 16)) >>> 0;
  }

  function trialSeeds(seed, legacy) {
    if (legacy) {
      const move = [seed + 1000, seed + 2000];
      return { layout: seed + 12345, move, click: move.slice() };
    }
    const stream = id => mix32(mix32(seed) ^ id);
    return { layout: stream(1), move: [stream(2), stream(3)], click: [stream(4), stream(5)] };
  }

  function variedStart(object, draw) {
    // Exclude initial contact in either direction, including both shadows.
    const allowed = [];
    for (let x = 0; x < RING; x++) {
      if (x !== START[1] && !touching(x, 0) && !touching(x, SHADOW_OFFSET)
          && !touching(0, x + SHADOW_OFFSET) && !touching(x, object[1])) allowed.push(x);
    }
    return [0, allowed[Math.floor(draw * allowed.length)]];
  }

  // ---- agents: one plugin file calls PCE.addAgent(label, factory) once
  const agents = [];
  const problems = [];   // shown on the page: a browser hides the text of errors thrown by files opened from disk
  const pluginFiles = [];   // the files that called PCE.addAgent, so the page can name a file that never did
  function refuse(message) { problems.push(message); throw new Error(message); }
  // description (optional): one line about the agent, shown on the page under the lists.
  function addAgent(label, factory, description) {
    if (typeof document !== "undefined" && document.currentScript) pluginFiles.push(document.currentScript.src);
    if (typeof label !== "string" || !label.trim()) refuse("PCE.addAgent: the first argument must be a name (text).");
    if (typeof factory !== "function") refuse('PCE.addAgent("' + label + '"): the second argument must be a function factory(seed).');
    if (agents.some((a) => a.label === label)) refuse('PCE.addAgent: there is already an agent called "' + label + '".');
    agents.push({ label: label, factory: factory, description: description || "" });
  }

  // ---- one trial, advanced substep by substep so the page can run it in real time
  class Trial {
    // players: two { label, factory } entries, e.g. from PCE.agents. Same seed = same trial.
    constructor(player0, player1, seed, { legacy = false, layout = "standard" } = {}) {
      if (typeof legacy !== "boolean") throw new Error("PCE.Trial: legacy must be true or false.");
      if (!Number.isFinite(seed)) throw new Error("PCE.Trial: the seed must be a finite number.");
      if (!legacy && (seed >>> 0) !== seed) throw new Error("PCE.Trial: use an integer seed from 0 to 4294967295.");
      if (layout !== "standard" && (layout !== "varied" || legacy)) {
        throw new Error("PCE.Trial: use standard layout, or varied outside legacy mode.");
      }
      this.legacy = legacy;
      this.layout = layout;
      this.labels = [player0.label, player1.label];
      this.seed = seed;
      this.seeds = trialSeeds(seed, legacy);
      this.agents = [player0, player1].map((player, p) => {
        let step;
        try {
          const factory = player.factory;
          const options = { legacy, clickSeed: this.seeds.click[p] };
          step = legacy ? player.factory(this.seeds.move[p], options) : factory(this.seeds.move[p], options);
        }
        catch (e) { throw new Error('Agent "' + player.label + '": factory(seed) stopped with an error: ' + (e && e.message ? e.message : e)); }
        if (typeof step !== "function") throw new Error('Agent "' + player.label + '": factory(seed) must return a function step(moved, buzz).');
        return step;
      });
      const draw = random(this.seeds.layout, { legacy });
      const first = 50 + Math.floor(draw() * 201);   // 50..250
      this.object = [first, wrap(first + RING / 2)];   // each player has its own fixed object; only that player feels it
      this.start = layout === "varied" ? variedStart(this.object, draw()) : START.slice();
      this.pos = this.start.slice();
      this.origin = this.start.slice();
      this.move = [0, 0];            // move being carried out in the current step
      this.decisions = [[], []];
      this.buzzSum = [0, 0];         // substeps with contact in the current step
      this.mask = [0, 0];            // bitwise union of simultaneous sources
      this.contact = [null, null];   // what each player touches now: "partner", "shadow", "object" or null
      this.lastContact = [null, null];
      this.episodes = [[], []];      // contact episodes { kind, start, end } in substeps
      this.click = [null, null];     // first click of each player: { t, pos, target }
      this.history = { t: [], pos: [[], []], contact: [[], []] };   // one sample per step, for drawing
      this.button = [false, false];  // is the click button down? (every press, not only the first click)
      // every substep, for saving the trial in the format of the experiment's data files
      this.record = { pos: [0, 1].map(() => new Float64Array(TOTAL_SUBSTEPS)),
        buzz: [0, 1].map(() => new Uint8Array(TOTAL_SUBSTEPS)), button: [0, 1].map(() => new Uint8Array(TOTAL_SUBSTEPS)),
        mask: [0, 1].map(() => new Uint8Array(TOTAL_SUBSTEPS)) };
      this.i = 0;                    // substeps done
      this.t = 0;
    }

    get done() { return this.i >= TOTAL_SUBSTEPS; }

    step() {   // one substep (2 ms)
      if (this.done) return;
      const phase = this.i % SUBSTEPS + 1;
      const endOfStep = phase === SUBSTEPS;
      for (let p = 0; p < 2; p++) {
        if (this.contact[p]) this.buzzSum[p]++;   // the sensor reading from the end of the previous substep
        if (phase === 1) this.origin[p] = this.pos[p];
        this.pos[p] = this.legacy ? wrap(this.pos[p] + this.move[p] / SUBSTEPS)
          : wrap(this.origin[p] + this.move[p] * (phase / SUBSTEPS));
        if (endOfStep) this.button[p] = this.askAgent(p);   // like the move, the answer holds for the next 20 ms
      }
      for (let p = 0; p < 2; p++) this.sense(p);
      for (let p = 0; p < 2; p++) {
        // A decision at i sees buzz from i-10 through i-1. Scoring also
        // sees sample i, so a fresh contact may coincide with a press.
        if (endOfStep && this.button[p] && !this.click[p]) this.click[p] = this.clickRecord(p);
        this.record.pos[p][this.i] = this.pos[p];
        this.record.mask[p][this.i] = this.mask[p];
        this.record.buzz[p][this.i] = this.contact[p] ? 1 : 0;
        this.record.button[p][this.i] = this.button[p] ? 1 : 0;
      }
      if (this.i % SUBSTEPS === 0) {
        const h = this.history;
        h.t.push(this.t);
        for (let p = 0; p < 2; p++) { h.pos[p].push(this.pos[p]); h.contact[p].push(this.contact[p]); }
      }
      this.i++;
      this.t = this.i * SUBSTEP_SECONDS;
    }

    // The whole agent interface: two numbers in, { move, click } out.
    askAgent(p) {
      const name = 'Agent "' + this.labels[p] + '"';
      const moved = this.move[p], buzz = this.buzzSum[p] / SUBSTEPS;
      let out;
      try {
        const decide = this.agents[p];
        out = this.legacy ? this.agents[p](moved, buzz) : decide(moved, buzz);
      }
      catch (e) { throw new Error(name + " stopped with an error: " + (e && e.message ? e.message : e)); }
      const expected = name + ": step() must return { move: a number, click: true or false }, but ";
      if (out === null || typeof out !== "object" || Array.isArray(out) || typeof out.then === "function") {
        throw new Error(expected + "it returned " + (out === undefined ? "nothing" : out && typeof out.then === "function"
          ? "a promise (step() cannot be async)" : Array.isArray(out) ? "a list" : typeof out === "string" ? "text" : String(out)) + ".");
      }
      const requestedMove = out.move;
      const click = this.legacy && out.click === undefined ? false : out.click;
      if (!Number.isFinite(requestedMove)) throw new Error(expected + "move must be finite.");
      if (typeof click !== "boolean") throw new Error(expected + "click must be true or false.");
      this.move[p] = Math.max(-MAX_MOVE, Math.min(MAX_MOVE, requestedMove));
      this.decisions[p].push({ i: this.i, moved, buzz, requestedMove, move: this.move[p], click });
      this.buzzSum[p] = 0;
      return click;
    }

    sense(p) {
      const me = this.pos[p], other = this.pos[1 - p];
      const hit = this.legacy ? legacyTouching : touching;
      const mask = (hit(me, other) ? CONTACT.partner : 0)
        | (hit(me, wrap(other + SHADOW_OFFSET)) ? CONTACT.shadow : 0)
        | (hit(me, this.object[p]) ? CONTACT.object : 0);
      this.mask[p] = mask;
      const kind = mask & CONTACT.partner ? "partner" : mask & CONTACT.shadow ? "shadow" : mask ? "object" : null;
      this.contact[p] = kind;
      if (!kind) return;
      this.lastContact[p] = { kind, mask, i: this.i };
      const list = this.episodes[p], open = list[list.length - 1];
      // Bridge fewer than 15 consecutive silent samples, preserving the
      // union of all sources across the episode, including overlaps.
      if (open && this.i - open.end <= MIN_CONTACT) {
        open.end = this.i;
        open.mask |= mask;
        if (!this.legacy && mixed(open.mask)) open.kind = "mixed";
      } else {
        list.push({ kind: !this.legacy && mixed(mask) ? "mixed" : kind, mask, start: this.i, end: this.i });
      }
    }

    clickRecord(p) {
      const last = this.lastContact[p];
      const scored = last && this.i - last.i <= CLICK_WINDOW ? last : null;
      const mask = scored ? scored.mask : 0;
      const lagMs = scored ? 2 * (this.i - scored.i) : null;
      const prior = this.record.mask[p];
      let inputMask = 0;
      for (let k = Math.max(0, this.i - SUBSTEPS); k < this.i; k++) inputMask |= prior[k];
      const pressMask = lagMs === 0 ? mask : 0;
      const decision = this.decisions[p][this.decisions[p].length - 1];
      return { i: this.i, t: this.t, pos: this.pos[p], target: scored ? scored.kind : "nothing",
        mask, sources: sources(mask), ambiguous: mixed(mask), lagMs, pressMask,
        atPress: lagMs === 0, grace: lagMs !== null && lagMs > 0,
        newContact: Boolean(pressMask & ~prior[this.i - 1]),
        inputBuzz: decision ? decision.buzz : null, inputMask };
    }

    // Contacts of player p so far, by kind. A contact counts when its first and last sample are at least 30 ms apart.
    contacts(p) {
      const count = { n: 0, partner: 0, shadow: 0, object: 0, mixed: 0 };
      for (const e of this.episodes[p]) if (e.end - e.start >= MIN_CONTACT) { count.n++; count[e.kind]++; }
      return count;
    }

    // The trial so far as CSV text with the columns of the experiment's data files, one row per substep (2 ms).
    // Positions are written as the device's encoder would read them: rounded to whole ticks.
    csv() {
      const r = this.record, rows = [CSV_HEADER], shadow = SHADOW_OFFSET.toFixed(1);
      const encoder = (pos) => wrap(Math.round(pos / TICK) * TICK);
      for (let i = 0; i < this.i; i++) {
        rows.push([i, i / SUBSTEPS_PER_SECOND, this.object[0], this.object[1], r.buzz[0][i], r.buzz[1][i],
          encoder(r.pos[0][i]), r.button[0][i], shadow, encoder(r.pos[1][i]), r.button[1][i], shadow].join(","));
      }
      return rows.join("\n") + "\n";
    }

    // Exact simulation log. No executable agent code or operating-system
    // events are required to replay the actions, including keyboard play.
    log(metadata = this.metadata === undefined ? {} : this.metadata) {
      if (!this.done) throw new Error("PCE.Trial.log: finish the trial first.");
      const record = {};
      for (const key of Object.keys(this.record)) record[key] = this.record[key].map(a => Array.from(a));
      const summary = { version: LOG_VERSION, seed: this.seed, seeds: this.seeds, legacy: this.legacy,
        layout: this.layout, start: this.start, object: this.object, labels: this.labels,
        metadata, decisions: this.decisions, click: this.click, episodes: this.episodes };
      // Return a snapshot even if the caller edits it before saving.
      return { ...JSON.parse(JSON.stringify(summary)), record };
    }

    run() { while (!this.done) this.step(); return this; }
  }

  // Compare JSON values independently of key order. The expected tree
  // comes from the simulator; never use the log to load an agent.
  function compare(expected, actual, path) {
    if (actual === expected) return;
    if (expected && actual && typeof expected === "object" && typeof actual === "object"
        && Array.isArray(actual) === Array.isArray(expected)) {
      if (Array.isArray(expected)) {
        if (expected.length === actual.length) {
          for (let i = 0; i < expected.length; i++) {
            if (expected[i] !== actual[i]) compare(expected[i], actual[i], path + "[" + i + "]");
          }
          return;
        }
      } else if (Object.keys(expected).length === Object.keys(actual).length) {
        for (const key of Object.keys(expected)) compare(expected[key], actual[key], path + "." + key);
        return;
      }
    }
    throw new Error("PCE.replay: mismatch at " + path);
  }

  function replay(log) {
    if (!log || log.version !== LOG_VERSION || !Array.isArray(log.labels) || log.labels.length !== 2
        || !log.labels.every(label => typeof label === "string") || !Array.isArray(log.decisions)
        || log.decisions.length !== 2 || !log.decisions.every(a => Array.isArray(a) && a.length === TOTAL_SUBSTEPS / SUBSTEPS)) {
      throw new Error("PCE.replay: expected a complete " + LOG_VERSION + " log.");
    }
    const players = log.labels.map((label, p) => ({
      label, factory() {
        let index = 0;
        return function () {
          const d = log.decisions[p][index++];
          if (!d) throw new Error("missing decision");
          return { move: d.requestedMove, click: d.click };
        };
      }
    }));
    const t = new Trial(players[0], players[1], log.seed, { legacy: log.legacy, layout: log.layout }).run();
    t.metadata = log.metadata;
    compare(t.log(), log, "trial");
    return t;
  }

  // ---- LSTM maths for agents that are a small recurrent network
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));

  function vectorLength(values, name) {
    if (!(Array.isArray(values) || ArrayBuffer.isView(values)) || !Number.isInteger(values.length) || !values.length) {
      throw new TypeError(name + " must be a nonempty flat array or typed array.");
    }
    return values.length;
  }

  function finiteVector(values, name, expected) {
    const length = vectorLength(values, name);
    if (expected !== undefined && length !== expected) {
      throw new RangeError(name + " has the wrong shape: expected " + expected + " values, received " + length + ".");
    }
    for (let i = 0; i < length; i++) {
      if (!Number.isFinite(values[i])) throw new TypeError(name + "[" + i + "] must be a finite number.");
    }
    return values;
  }

  // Keras one-layer LSTM. Copy validated weights once per network, never per step.
  // Flat row-major matrices, with gates in input, forget, candidate, output order.
  function lstm(weights) {
    if (!weights || typeof weights !== "object") throw new TypeError("PCE.lstm: expected an object of weights.");
    const read = (key, count) => new Float64Array(finiteVector(weights[key], "PCE.lstm: " + key, count));
    const bias = read("bias"), kernel = read("kernel"), moveBias = read("moveBias");
    const gates = bias.length, units = gates / 4, nIn = kernel.length / gates, nMoves = moveBias.length;
    if (!Number.isInteger(units) || !Number.isInteger(nIn)) {
      throw new RangeError("PCE.lstm: invalid shape. Expected 4 biases per unit and one kernel row per input.");
    }
    const recurrent = read("recurrent", units * gates);
    const moveKernel = read("moveKernel", units * nMoves);
    const clickBias = weights.clickBias;
    const hasClick = weights.clickKernel !== undefined || clickBias !== undefined;
    if (hasClick && !Number.isFinite(clickBias)) {
      throw new TypeError("PCE.lstm: supply both clickKernel and a finite clickBias, or omit both.");
    }
    const clickKernel = hasClick ? read("clickKernel", units) : null;
    const h = new Float64Array(units), c = new Float64Array(units), z = new Float64Array(gates);
    return function net(inputs) {
      finiteVector(inputs, "PCE.lstm: inputs", nIn);
      for (let j = 0; j < gates; j++) {
        let s = bias[j];
        for (let i = 0; i < nIn; i++) s += inputs[i] * kernel[i * gates + j];
        for (let i = 0; i < units; i++) s += h[i] * recurrent[i * gates + j];
        if (!Number.isFinite(s)) throw new RangeError("PCE.lstm: gate calculation overflowed.");
        z[j] = s;
      }
      for (let j = 0; j < units; j++) {
        c[j] = sigmoid(z[units + j]) * c[j] + sigmoid(z[j]) * Math.tanh(z[2 * units + j]);
        h[j] = sigmoid(z[3 * units + j]) * Math.tanh(c[j]);
      }
      const moveLogits = new Float64Array(nMoves);
      for (let k = 0; k < nMoves; k++) {
        let s = moveBias[k];
        for (let i = 0; i < units; i++) s += h[i] * moveKernel[i * nMoves + k];
        if (!Number.isFinite(s)) throw new RangeError("PCE.lstm: move calculation overflowed.");
        moveLogits[k] = s;
      }
      let clickChance = 0;
      if (hasClick) {
        let s = clickBias;
        for (let i = 0; i < units; i++) s += h[i] * clickKernel[i];
        if (!Number.isFinite(s)) throw new RangeError("PCE.lstm: click calculation overflowed.");
        clickChance = sigmoid(s);
      }
      return { moveLogits, clickChance };
    };
  }

  // Draw from softmax(logits). Use -Infinity to exclude a class from the draw.
  function sample(logits, rand) {
    const n = vectorLength(logits, "PCE.sample: logits");
    let max = -Infinity;
    for (let k = 0; k < n; k++) {
      const score = logits[k];
      if (!Number.isFinite(score) && score !== -Infinity) {
        throw new TypeError("PCE.sample: logits[" + k + "] must be finite or -Infinity.");
      }
      if (score > max) max = score;
    }
    if (max === -Infinity) throw new RangeError("PCE.sample: at least one logit must be finite.");
    if (typeof rand !== "function") throw new TypeError("PCE.sample: expected a random number function.");
    const weights = new Float64Array(n);
    let sum = 0;
    for (let k = 0; k < n; k++) {
      weights[k] = Math.exp(logits[k] - max);
      sum += weights[k];
    }
    const draw = rand();
    if (!Number.isFinite(draw) || draw < 0 || draw >= 1) {
      throw new RangeError("PCE.sample: random number must be in [0, 1).");
    }
    let r = draw * sum, last = -1;
    for (let k = 0; k < n; k++) {
      if (weights[k] === 0) continue;
      last = k;
      r -= weights[k];
      if (r <= 0) return k;
    }
    return last;   // A rounding remainder must never select a masked class.
  }

  const PCE = { RING, WIDTH, SHADOW_OFFSET, STEP_SECONDS, SUBSTEPS, SUBSTEPS_PER_SECOND, TRIAL_SECONDS, TICK, MAX_MOVE,
    wrap, signedDistance, touching, random, agents, problems, pluginFiles, addAgent, Trial, lstm, sample,
    CONTACT, LOG_VERSION, replay };
  root.PCE = PCE;
  if (typeof module !== "undefined" && module.exports) module.exports = PCE;
})(typeof window !== "undefined" ? window : globalThis);
