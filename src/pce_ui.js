// Offline browser runner. The simulation itself lives in pce_sim.js.
(function () {
  "use strict";
  const P = window.PCE;
  if (!P) return; // Keep the extraction instructions visible if the engine is missing.
  const thisFile = document.currentScript;
  const el = id => document.getElementById(id);
  function setText(id, value) {
    const item = el(id);
    if (item.textContent !== value) item.textContent = value;
  }

  const COLOR = ["#bd392f", "#295faa"], GREY = "#607582", ORANGE = "#c06000";
  const TRACE_HEIGHT = 138, KEY_MOVE = 5.5;
  const TARGET = {partner: "partner", shadow: "shadow", object: "fixed object"};
  const loadProblems = P.problems;
  let knownProblems = 0;
  let players, trial, metadata, finished;
  let trialNumber = 0, clock = 0, secondsSinceEnd = 0, lastFrame = 0, started = 0;
  let paused = false, trialProblem = "", agentSpeed = "1", clickKey = false;
  let width = 0, ringSize = 0, scale = 1, pulse = false;
  const keys = Object.create(null), transitions = [];
  // A frame can cover several simulation decisions. Never apply a key
  // retroactively to one that precedes its browser dispatch.
  function enqueue(key, down) {
    const now = performance.now();
    const simSeconds = clock + Math.max(0, now - lastFrame) / 1000;
    const eligibleRow = Math.max(trial.i, Math.ceil(simSeconds * P.SUBSTEPS_PER_SECOND));
    transitions.push({key, down, eligibleRow});
    metadata.events.push({event: down ? "keydown" : "keyup", value: key,
      row: trial.i, eligibleRow, elapsedMs: Math.round(now - started)});
  }
  const keyboard = {label: "You (keyboard)", factory: () => () => {
    while (transitions.length && transitions[0].eligibleRow <= trial.i) {
      const {key, down} = transitions.shift();
      keys[key] = down;
      if (key === " " && down) clickKey = true;
    }
    const click = clickKey || !!keys[" "];
    clickKey = false;
    return {move: ((keys.ArrowRight ? 1 : 0) - (keys.ArrowLeft ? 1 : 0)) * KEY_MOVE, click};
  }};

  // Report missing or broken plugin files on the page, not only in the browser console.
  const NO_AGENT = " did not add an agent: it has an error (see the browser console) or never calls PCE.addAgent.";
  const forget = (text) => { if (loadProblems.includes(text)) loadProblems.splice(loadProblems.indexOf(text), 1); };
  window.addEventListener("error", (e) => {
    if (e.target && e.target.tagName === "IMG") return;   // the logo is optional
    const file = e.target && e.target.src;
    const text = file ? "Could not load " + e.target.getAttribute("src") + "." : "A script stopped with an error; the details are in the browser console.";
    const alreadyExplained = !file && loadProblems.length > knownProblems;   // PCE.addAgent has just said what is wrong
    if (file) forget(e.target.getAttribute("src") + NO_AGENT);   // some browsers report a missing file only after the page is ready
    if (!alreadyExplained && !loadProblems.includes(text)) loadProblems.push(text);
    knownProblems = loadProblems.length;
  }, true);

  // ---- who plays, and from whose side we look
  const chosen = (p) => players[+el("player" + p).value];
  const humanSide = () => (chosen(0) === keyboard ? 0 : chosen(1) === keyboard ? 1 : -1);
  const isHuman = () => humanSide() >= 0;
  const mySide = () => Math.max(0, humanSide());
  const partnerHidden = () => isHuman() && !el("showPartner").checked && !(trial && trial.done);

  function fillLists() {
    const available = P.agents.filter(agent => agent.label.trim() !== keyboard.label);
    if (available.length !== P.agents.length) {
      loadProblems.push('“You (keyboard)” is reserved. Rename your agent and reload.');
    }
    players = available.concat([keyboard]);
    // Remember the actual selection even when a controller failed to initialize.
    const previous = [0, available.length > 1 ? 1 : 0];
    for (let p = 0; p < 2; p++) {
      const list = el("player" + p);
      players.forEach((agent, i) => list.add(new Option(agent.label, i)));
      list.value = previous[p];
      list.disabled = !available.length;
      list.onchange = () => {
        // Selecting the keyboard on the opposite side swaps seats, never opponents.
        if (chosen(0) === keyboard && chosen(1) === keyboard) {
          el("player" + (1 - p)).value = previous[p];
        }
        previous[0] = +el("player0").value;
        previous[1] = +el("player1").value;
        trialNumber = 0;
        newTrial();
      };
    }
    el("restart").disabled = !available.length;
  }

  // Store only trial controls and game keys. No wall-clock dates, paths or identities.
  function note(event, value) {
    if (trial && !trial.done && metadata) metadata.events.push({
      event, value, row: trial.i, elapsedMs: Math.round(performance.now() - started)
    });
  }

  function clearKeys() {
    transitions.length = 0;
    keys.ArrowLeft = keys.ArrowRight = keys[" "] = clickKey = false;
    buzzSound(false);
  }

  function newTrial() {
    if (players.length < 2) return;
    rememberFinished();
    const human = isHuman();
    if (!el("speed").disabled) agentSpeed = el("speed").value;
    el("speed").disabled = human;
    el("speed").value = human ? "1" : agentSpeed;
    el("showPartnerRow").hidden = el("soundRow").hidden = !human;
    el("showPartner").checked = false;
    el("repeatRow").hidden = el("autoRow").hidden = human;
    if (human) el("autosave").checked = false;
    setText("model", [...new Set([chosen(0).description, chosen(1).description].filter(Boolean))].join("\n"));
    trialNumber++;
    trialProblem = "";
    clock = secondsSinceEnd = 0;
    paused = pulse = false;
    clearKeys();
    const seed = human ? 1 + Math.floor(Math.random() * 1e6) : trialNumber;
    metadata = {
      build: window.PCE_BUILD || null, trialNumber, keyboardSide: humanSide(),
      speed: Number(el("speed").value), sound: human && el("sound").checked,
      assisted: false, events: [], longestFrameMs: 0, interruptions: 0
    };
    try {
      trial = new P.Trial(chosen(0), chosen(1), seed, {layout: el("layout").value});
    } catch (e) { trial = null; trialProblem = e.message; }
    // Initializing an audio device can block. Do it before starting the
    // trial clock, then use the same monotonic time base as keyboard events.
    started = performance.now();
    if (human) { el("play").focus(); wakeAudio(); }
    readout();
    started = lastFrame = performance.now();
  }

  function setPause(value, reason) {
    if (!trial || trial.done || trialProblem || paused === value) return;
    paused = value;
    note(value ? "pause" : "resume", reason);
    if (paused) metadata.interruptions++;
    clearKeys();
    pulse = false;
    lastFrame = performance.now();
    if (!paused && isHuman()) el("play").focus();
    readout();
  }

  function advance(seconds) {
    pulse = false;
    if (!trial || trial.done || trialProblem || paused) return;
    clock += seconds * Number(el("speed").value);
    const due = Math.floor(clock * P.SUBSTEPS_PER_SECOND + 1e-6);
    const me = mySide();
    try {
      // Preserve even a one-sample pulse until at least one display update.
      while (trial.i < due && !trial.done) {
        trial.step();
        if (trial.contact[me]) pulse = true;
      }
    } catch (e) {
      trialProblem = e.message;
      clearKeys();
    }
  }

  function rememberFinished() {
    if (!trial || !trial.done || (finished && finished.trial === trial)) return;
    metadata.elapsedMs = Math.round(performance.now() - started);
    finished = {trial, number: trialNumber, metadata};
    setText("file", "Trial " + trialNumber + " · " + trial.labels.join(" / ") +
      " · " + trial.layout + " · seed " + trial.seed + (metadata.assisted ? " · practice" : ""));
    setText("download", "");
    el("save").disabled = el("log").disabled = false;
    // Only the transition to complete can trigger an automatic download.
    if (metadata.keyboardSide < 0 && el("autosave").checked) saveTrial("csv");
  }

  function saveTrial(format) {
    if (!finished) return;
    const t = finished.trial, json = format === "json";
    const who = p => "P" + p + "-" + t.labels[p].replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "").slice(0, 36);
    try {
      const link = document.createElement("a");
      const data = json ? JSON.stringify(t.log(finished.metadata)) : t.csv();
      link.href = URL.createObjectURL(new Blob([data], {type: json ? "application/json" : "text/csv"}));
      link.download = "pce_sim_trial-" + String(finished.number).padStart(3, "0") + "_" + who(0) + "_" + who(1) +
        "_" + t.layout + "_seed-" + t.seed + "." + format;
      link.hidden = true;
      document.body.appendChild(link);
      // Safari can request permission after dispatch. Keep the URL alive for the dialog.
      setTimeout(() => { link.remove(); URL.revokeObjectURL(link.href); }, 60000);
      link.click();
      setText("download", format.toUpperCase() + " download requested. Check your downloads or retry.");
    } catch (e) { setText("download", "Download failed. Try again. " + e.message); }
  }

  // ---- sound: one quiet tone, switched on while the person's avatar is touching something
  let audio = null, volume = null, toneOn = false;
  function wakeAudio() {   // browsers allow sound only after a key press or a mouse click
    if (!isHuman() || !el("sound").checked) return;
    try {
      if (!audio) {
        audio = new (window.AudioContext || window.webkitAudioContext)();
        const tone = audio.createOscillator();
        volume = audio.createGain();
        tone.type = "square"; tone.frequency.value = 110; volume.gain.value = 0;
        tone.connect(volume); volume.connect(audio.destination); tone.start();
      }
      if (audio.state === "suspended") audio.resume().catch(() => note("audio", "unavailable"));
    } catch (e) { audio = volume = null; note("audio", "unavailable"); }   // no sound available: the orange ring still shows the buzz
  }
  function buzzSound(on) {
    if (!volume || on === toneOn) return;
    toneOn = on;
    volume.gain.setTargetAtTime(on ? 0.12 : 0, audio.currentTime, 0.01);
  }

  function resize() {
    scale = window.devicePixelRatio || 1;
    width = Math.max(1, el("play").clientWidth);
    ringSize = Math.floor(Math.min(width, Math.max(275, window.innerHeight - 388), 550));
    for (const [id, height] of [["ring", ringSize], ["trace", TRACE_HEIGHT]]) {
      const c = el(id);
      c.width = Math.round(width * scale); c.height = Math.round(height * scale);
      c.style.width = width + "px"; c.style.height = height + "px";
    }
  }

  function context(id, height) {
    const g = el(id).getContext("2d");
    g.setTransform(scale, 0, 0, scale, 0, 0);
    g.clearRect(0, 0, width, height);
    g.textAlign = "center"; g.textBaseline = "middle";
    return g;
  }

  function drawRing() {
    const g = context("ring", ringSize);
    const cx = width / 2, cy = ringSize / 2, R = ringSize * 0.4;
    const r = R * Math.PI * P.WIDTH / P.RING;   // half an avatar width, in pixels along the ring
    const angle = (pos) => pos / P.RING * 2 * Math.PI - Math.PI / 2;   // position 0 is at the top, + goes clockwise
    const at = (pos, radius) => [cx + Math.cos(angle(pos)) * radius, cy + Math.sin(angle(pos)) * radius];
    const circle = (pos, color, filled) => {
      const [x, y] = at(pos, R);
      g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI);
      g.fillStyle = filled ? color : "#fff"; g.fill();
      if (!filled) { g.lineWidth = 2; g.strokeStyle = color; g.stroke(); }
    };
    const square = (pos, filled) => {
      const [x, y] = at(pos, R), side = r * 1.7;
      g.fillStyle = filled ? GREY : "#fff"; g.fillRect(x - side / 2, y - side / 2, side, side);
      if (!filled) { g.lineWidth = 2; g.strokeStyle = GREY; g.strokeRect(x - side / 2, y - side / 2, side, side); }
    };
    // The legend stays outside the track, so labels cannot cover a crossing.
    g.strokeStyle = "#eaf0f2";
    g.lineWidth = 2 * r;
    g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.stroke();
    g.strokeStyle = "#9eb1b8";
    g.lineWidth = 1.25;
    g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.stroke();
    for (let i = 0; i < P.RING; i += 10) {
      g.beginPath();
      g.moveTo(...at(i, R - r - 5));
      g.lineTo(...at(i, R - r - (i % 50 ? 8 : 13)));
      g.stroke();
    }
    if (!trial) return;
    const me = mySide(), partner = 1 - me, hidden = partnerHidden();
    if (!hidden) {
      if (el("all").checked) {
        circle(P.wrap(trial.pos[me] + P.SHADOW_OFFSET), COLOR[me], false);
        square(trial.object[partner], false);
      }
      square(trial.object[me], true);
      circle(P.wrap(trial.pos[partner] + P.SHADOW_OFFSET), COLOR[partner], false);
      circle(trial.pos[partner], COLOR[partner], true);
    }
    const [x, y] = at(trial.pos[me], R);
    const touching = pulse || trial.contact[me];
    if (touching) {
      g.beginPath(); g.arc(x, y, r + 6, 0, 2 * Math.PI);
      g.lineWidth = 4; g.strokeStyle = ORANGE; g.stroke();
    }
    // Leave the other colour visible at exact overlap.
    circle(trial.pos[me], COLOR[me], true);
    if (!hidden && P.touching(...trial.pos)) {
      const [ox, oy] = at(trial.pos[partner], R);
      g.beginPath(); g.arc(ox, oy, r * .64, 0, 2 * Math.PI);
      g.fillStyle = COLOR[partner]; g.fill();
    }
    for (const p of hidden ? [me] : [me, partner]) {
      const c = trial.click[p];
      if (!c || (!(isHuman() && p === me) && !el("clicks").checked)) continue;
      const [dx, dy] = at(c.pos, R + (p === me ? 1 : -1) * (r + 10));
      g.beginPath(); g.arc(dx, dy, trial.t - c.t < 1 ? 6 : 4, 0, 2 * Math.PI);
      g.fillStyle = COLOR[p]; g.fill();
      g.lineWidth = 1; g.strokeStyle = "#fff"; g.stroke();
    }
    g.fillStyle = "#192f3b";
    g.font = "600 " + Math.min(33, Math.floor(R * .27)) + "px system-ui";
    g.fillText(trial.t.toFixed(1) + " s", cx, cy - 10);
    g.fillStyle = touching && !paused ? ORANGE : "#506571";
    g.font = "600 13px system-ui";
    g.fillText(trialProblem ? "Stopped" : trial.done ? "Complete" : paused ? "Paused" :
      touching ? "Contact" : isHuman() ? "Find the partner" : "Observing", cx, cy + 20);
  }

  function drawTrace() {   // positions against time: me, the partner, the partner's shadow (dashed), my fixed object (dotted)
    if (partnerHidden()) return;
    const g = context("trace", TRACE_HEIGHT);
    const left = 46, right = width - 10, top = 8, bottom = TRACE_HEIGHT - 34;
    const X = (t) => left + t / P.TRIAL_SECONDS * (right - left);
    const Y = (pos) => bottom - pos / P.RING * (bottom - top);
    g.strokeStyle = g.fillStyle = "#506571"; g.lineWidth = 1; g.font = "12px Arial";
    g.beginPath(); g.moveTo(left, top); g.lineTo(left, bottom); g.lineTo(right, bottom);
    for (let t = 0; t <= P.TRIAL_SECONDS; t += 10) { g.moveTo(X(t), bottom); g.lineTo(X(t), bottom + 4); g.fillText(t, X(t), bottom + 12); }
    g.fillText("time (s)", (left + right) / 2, bottom + 26);
    g.save(); g.translate(11, (top + bottom) / 2); g.rotate(-Math.PI / 2); g.fillText("position", 0, 0); g.restore();
    g.textAlign = "right";
    for (const pos of [0, 300, 600]) { g.moveTo(left - 4, Y(pos)); g.lineTo(left, Y(pos)); g.fillText(pos, left - 7, Y(pos)); }
    g.stroke();
    if (!trial) return;

    const h = trial.history, me = mySide(), partner = 1 - me;
    const line = (p, color, lineWidth, dash, offset) => {
      g.beginPath(); g.strokeStyle = color; g.lineWidth = lineWidth; g.setLineDash(dash);
      let previous = null;
      for (let k = 0; k < h.t.length; k++) {
        const pos = P.wrap(h.pos[p][k] + offset);
        const jump = previous === null || Math.abs(pos - previous) > P.RING / 2;   // went around the ring: lift the pen
        g[jump ? "moveTo" : "lineTo"](X(h.t[k]), Y(pos));
        previous = pos;
      }
      g.stroke(); g.setLineDash([]);
    };
    g.strokeStyle = GREY; g.setLineDash([1, 3]);
    g.beginPath(); g.moveTo(left, Y(trial.object[me])); g.lineTo(right, Y(trial.object[me])); g.stroke(); g.setLineDash([]);
    line(partner, "#7d879c", 1, [4, 3], P.SHADOW_OFFSET);
    line(partner, COLOR[partner], 1.3, [], 0);
    line(me, COLOR[me], 1.3, [], 0);
    g.fillStyle = ORANGE;
    for (let k = 0; k < h.t.length; k++) if (h.contact[me][k]) g.fillRect(X(h.t[k]) - 1, Y(h.pos[me][k]) - 3, 2, 6);
    for (const p of [me, partner]) {
      const c = trial.click[p];
      if (!c || (!(isHuman() && p === me) && !el("clicks").checked)) continue;
      g.beginPath(); g.arc(X(c.t), Y(c.pos), 5, 0, 2 * Math.PI); g.fillStyle = COLOR[p]; g.fill();
      g.lineWidth = 1.5; g.strokeStyle = "#fff"; g.stroke();
      g.strokeStyle = COLOR[p]; g.lineWidth = 1; g.setLineDash([5, 3]);
      g.beginPath(); g.moveTo(X(c.t), top); g.lineTo(X(c.t), bottom); g.stroke(); g.setLineDash([]);
    }
  }

  function explain(c) {
    if (!c) return "No click.";
    if (!c.mask) return "No contact in the previous 500 ms.";
    const who = c.sources.map(kind => TARGET[kind]).join(" + ");
    const when = c.grace ? c.lagMs + " ms before the click" : "at the click";
    return (c.ambiguous ? "Ambiguous contact" : "Contact") + " with " + who + " " + when + "." +
      (c.newContact ? " A new contact began on the scoring sample." : "");
  }

  function readout() {
    const me = mySide(), human = isHuman(), hidden = partnerHidden(), show = el("clicks").checked;
    el("chart").hidden = el("legend").hidden = el("episodes").hidden = hidden;
    el("assist").hidden = !metadata?.assisted;
    el("rowC").hidden = !human && !show;
    el("rowP").hidden = hidden || !show;
    el("pause").disabled = !trial || trial.done || !!trialProblem;
    el("showPartner").disabled = !trial || trial.done || !!trialProblem;
    setText("pause", paused ? "Resume" : "Pause");
    setText("problems", loadProblems.concat(trialProblem || []).join(" "));
    const focused = document.activeElement === el("play");
    el("summaryLink").hidden = !trial?.done;
    setText("keys", !trial || trialProblem ? "Check the agent files in Trial setup." :
      trial.done ? "Trial complete · Use New trial to start over." :
      paused ? "Use Resume or press P in the play area." :
      !human ? "Choose “You (keyboard)” to play either side in a new trial." :
      !focused ? "Click the ring or tab to it to use the game keys." :
      "← → Move · " + (trial.click[me] ? "First click recorded" : "Space to click") + " · P to pause · Enter to start over");
    el("keys").classList.toggle("attention", human && !paused && !focused && !trial?.done);
    setText("mode", human ? "Play · " + (me === 0 ? "Red" : "Blue") : "Watch agents");
    setText("trialId", trial ? "Trial " + trialNumber + (hidden ? "" : " · seed " + trial.seed) : "");
    setText("myLabel", human ? "Your click" : "Player 1 click");
    setText("otherLabel", human ? "Partner click" : "Player 2 click");
    setText("rT", trial ? trial.t.toFixed(1) + " s" : "—");
    const time = c => c ? c.t.toFixed(3) + " s" : "—";
    setText("rC", trial && (human || show) ? time(trial.click[me]) : "—");
    setText("rP", trial && !hidden && show ? time(trial.click[1 - me]) : "—");
    setText("perspective", (human ? "Your" : "Player 1") + " contacts");
    const count = !hidden && trial ? trial.contacts(me) : null;
    for (const [id, key] of [["rN","n"], ["rA","partner"], ["rS","shadow"], ["rF","object"], ["rM","mixed"]])
      setText(id, count ? String(count[key]) : "—");

    let message = human ? "Find the partner. All contacts give the same signal." :
      "The orange pulse shows what Player 1 feels. A click marks a guess about the partner.";
    if (!trial || trialProblem) message = "Check the agent files or choose another player.";
    else if (trial.done) {
      message = "Trial complete.";
      if (el("result").checked && (human || show)) {
        message = (human ? "You" : "Player 1") + " · " + explain(trial.click[me]);
        if (show) message += " " + (human ? "Partner" : "Player 2") + " · " + explain(trial.click[1 - me]);
      }
    } else if (paused) message = "Paused. Resume when ready.";
    else if (human && trial.click[me]) message = "First click recorded. The result appears at the end.";
    setText("msg", message);
  }

  function frame() {
    const now = performance.now();
    const delta = Math.max(0, now - lastFrame);
    lastFrame = now;
    if (trial && !trial.done && !paused && !trialProblem) {
      metadata.longestFrameMs = Math.max(metadata.longestFrameMs, Math.round(delta));
      if (delta > 100) {
        note("gapMs", Math.round(delta));
        if (isHuman()) setPause(true, "timing gap");
      }
      const last = pulse || !!trial.contact[mySide()];
      advance(Math.min(delta, 100) / 1000);
      const on = pulse || !!trial.contact[mySide()];
      if (isHuman() && on !== last) note("contactDisplay", on);
      if (isHuman()) buzzSound(on && !trial.done && !trialProblem && !paused && el("sound").checked);
    } else if (trial?.done && !isHuman() && el("repeat").checked && !el("help").open) {
      secondsSinceEnd += Math.min(delta, 100) / 1000;
      if (secondsSinceEnd >= 2) newTrial();
    }
    rememberFinished();
    readout();
    drawRing();
    drawTrace();
    requestAnimationFrame(frame);
  }

  // Shortcuts belong to the play area only. Native buttons, checkboxes,
  // selects and dialog controls always retain their normal keyboard behavior.
  const play = el("play");
  play.addEventListener("keydown", e => {
    if (e.altKey || e.ctrlKey || e.metaKey || !["ArrowLeft", "ArrowRight", " ", "Enter", "p", "P"].includes(e.key)) return;
    e.preventDefault();
    if (e.repeat) return;
    if (e.key === "p" || e.key === "P") { setPause(!paused, "keyboard"); return; }
    if (e.key === "Enter") { newTrial(); return; }
    if (!isHuman() || paused || trialProblem || !trial || trial.done) return;
    enqueue(e.key, true);
    wakeAudio();
  });
  play.addEventListener("keyup", e => {
    if (isHuman() && !paused && trial && !trial.done && !trialProblem &&
        ["ArrowLeft", "ArrowRight", " "].includes(e.key)) enqueue(e.key, false);
  });
  play.addEventListener("blur", () => {
    if (isHuman()) note("leavePlay", true);
    clearKeys();
  });
  play.addEventListener("click", () => { play.focus(); wakeAudio(); });
  function lostFocus() {
    clearKeys();
    if (isHuman()) setPause(true, "lost focus");
  }
  window.addEventListener("blur", lostFocus);
  document.addEventListener("visibilitychange", () => { if (document.hidden) lostFocus(); });
  window.addEventListener("resize", resize);
  el("sound").onchange = () => {
    note("sound", el("sound").checked);
    if (el("sound").checked) wakeAudio(); else buzzSound(false);
  };
  el("speed").onchange = () => note("speed", Number(el("speed").value));
  el("showPartner").onchange = () => {
    if (!trial || trial.done || !isHuman()) return;
    const reveal = el("showPartner").checked;
    if (reveal) metadata.assisted = true;
    note("showPartner", reveal);
  };
  el("restart").onclick = newTrial;
  el("layout").onchange = () => { trialNumber = 0; newTrial(); };
  el("pause").onclick = () => setPause(!paused, "control");
  el("save").onclick = () => saveTrial("csv");
  el("log").onclick = () => saveTrial("json");
  el("guide").onclick = () => {
    const resume = trial && !trial.done && !paused;
    if (resume) setPause(true, "guide");
    el("help").onclose = () => { if (resume && !document.hidden) setPause(false, "guide"); };
    el("help").showModal();
  };

  window.addEventListener("load", () => {
    P.currentTrial = () => trial;
    fillLists();
    el("simulator").hidden = false;
    resize();
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(resize).observe(play);
    let plugins = false;
    for (const script of document.querySelectorAll("script[src]")) {
      const src = script.getAttribute("src");
      if (plugins && !P.pluginFiles.includes(script.src) && !loadProblems.some(text => text.includes(src)))
        loadProblems.push(src + NO_AGENT);
      if (script === thisFile) plugins = true;
    }
    if (players.length > 1) newTrial();
    else loadProblems.push("No agent was loaded. Check the script lines in index.html.");
    el("guide").disabled = false;
    el("startup").hidden = true;
    lastFrame = performance.now();
    requestAnimationFrame(frame);
  });
})();
