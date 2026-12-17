// Optional test dependency, separate from the simulator. Use an existing
// Playwright installation and its browsers, e.g. from the project root:
// NODE_PATH=/path/to/node_modules node scripts/browser-check.cjs chromium webkit
// Also supports firefox and installed chrome or msedge. With --fast,
// finish the first trial programmatically instead of waiting for 10x playback.
// Only synthetic inputs. No server, screenshots or permanent downloads.
"use strict";
const { strict: assert } = require("node:assert");
const { copyFile, mkdir, mkdtemp, readFile, rm, writeFile } = require("node:fs/promises");
const { tmpdir } = require("node:os");
const { pathToFileURL } = require("node:url");
const { join } = require("node:path");
const { createHash } = require("node:crypto");
const playwright = require("playwright");
const PCE = require("../src/pce_sim.js");
const url = pathToFileURL(join(__dirname, "..", "index.html")).href;
const fast = process.argv.includes("--fast");
const engines = process.argv.slice(2).filter(s => s !== "--fast");
if (!engines.length) engines.push("chromium");
const hash = text => createHash("sha256").update(text).digest("hex");

// Follow the starter guide in a disposable copy. Do not alter the user's
// index or load any locally installed agents.
async function checkStarter(page) {
  const root = join(__dirname, "..");
  const folder = await mkdtemp(join(tmpdir(), "PCE demo "));
  const file = join(folder, "index.html");
  const open = () => page.goto(pathToFileURL(file).href);
  const select = (side, label) => page.selectOption("#player" + side, { label });
  const labels = () => page.evaluate(() => PCE.currentTrial().labels);
  try {
    const html = await readFile(join(root, "index.html"), "utf8");
    await writeFile(file, html);
    await open();
    assert.ok(await page.locator("#startup").isVisible(), "Opening the HTML alone should explain extraction");
    assert.ok(await page.locator("#simulator").isHidden());

    for (const dir of ["src", "agents"]) await mkdir(join(folder, dir));
    for (const src of ["src/pce_sim.js", "src/pce_ui.js", "src/style.css", "src/build.js",
                      "agents/lstm_imitation.js", "agents/simple_rule.js"]) {
      await copyFile(join(root, src), join(folder, src));
    }
    const template = await readFile(join(root, "agents/template.js"), "utf8");
    const starter = template.replace('"My agent"', '"Local example"').replace("SPEED = 0;", "SPEED = 2;");
    await writeFile(join(folder, "agents/my_agent.js"), starter);
    const tag = '<script src="agents/my_agent.js"></script>';
    const custom = html.replace("<!-- " + tag + " -->", tag);
    assert.notEqual(custom, html, "Missing commented template registration");
    await writeFile(file, custom);
    await open();
    assert.ok(await page.locator("#startup").isHidden());
    assert.equal(await page.textContent("#problems"), "");
    await select(1, "Local example");
    await page.waitForFunction(() => PCE.currentTrial().decisions[1].some(d => Math.abs(d.move) === 2));
    await select(0, "You (keyboard)");
    assert.deepEqual(await labels(), ["You (keyboard)", "Local example"]);
    await select(1, "You (keyboard)");
    assert.deepEqual(await labels(), ["Local example", "You (keyboard)"]);
    await select(0, "You (keyboard)");
    assert.deepEqual(await labels(), ["You (keyboard)", "Local example"]);

    await writeFile(join(folder, "agents/reserved.js"), template.replace('"My agent"', '"You (keyboard)"'));
    await writeFile(file, custom.replace(tag, tag +
      '<script src="agents/reserved.js"></script><script src="agents/missing.js"></script>'));
    await open();
    const warning = page.locator("#problems");
    assert.match(await warning.textContent(), /reserved/);
    assert.match(await warning.textContent(), /missing[.]js/);
    const bounds = await warning.boundingBox();
    assert.ok(bounds && bounds.y >= 0 && bounds.y + bounds.height < page.viewportSize().height,
      "Starter mistakes must be visible before scrolling");
    assert.equal(await page.locator("#player0 option").filter({hasText:"You (keyboard)"}).count(), 1);
    await select(0, "You (keyboard)");
    assert.equal(await page.textContent("#mode"), "Play · Red");
  } finally {
    await page.goto("about:blank");
    await rm(folder, { recursive: true, force: true });
  }
}

async function check(name) {
  assert.ok(["chromium", "chrome", "firefox", "webkit", "msedge"].includes(name), "Unknown browser " + name);
  const installed = name === "chrome" || name === "msedge";
  const engine = installed ? playwright.chromium : playwright[name];
  const browser = await engine.launch(installed ? { channel: name } : {});
  let phase = "startup";
  try {
    // WebKit offline emulation can block file: navigation. The route below
    // always blocks HTTP(S), including during initial page load.
    const context = await browser.newContext({
      acceptDownloads: true, offline: name !== "webkit", viewport: { width: 1366, height: 950 }
    });
    const requests = [], downloads = [], errors = [];
    await context.route(/^https?:/i, route => {
      requests.push(route.request().url());
      return route.abort();
    });
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    page.on("pageerror", e => errors.push(e.message));
    page.on("download", d => downloads.push(d.suggestedFilename()));
    const el = id => page.locator("#" + id);
    const tick = () => page.evaluate(() => PCE.currentTrial().i);
    const frames = () => page.evaluate(() => new Promise(resolve =>
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
    const finish = () => page.evaluate(() => { PCE.currentTrial().run(); });
    const verifyUI = async () => {
      assert.deepEqual(requests, [], "The simulator must work offline");
      assert.deepEqual(errors, [], "Unhandled page errors");
      assert.equal((await el("problems").textContent()).trim(), "");
    };
    const download = async (action, type) => {
      const [file] = await Promise.all([page.waitForEvent("download"), action()]);
      assert.ok(file.suggestedFilename().toLowerCase().endsWith("." + type));
      assert.equal(await file.failure(), null);
      return readFile(await file.path(), "utf8");
    };
    const exported = async () => {
      const csv = await download(() => el("save").click(), "csv");
      const json = await download(() => el("log").click(), "json");
      const log = JSON.parse(json);
      assert.equal(csv.trimEnd().split("\n").length, 30001);
      assert.equal(hash(PCE.replay(log).csv()), hash(csv), "Replay must regenerate the downloaded CSV");
      const status = await el("download").textContent();
      assert.doesNotMatch(status, /\bsaved\b/i, "A browser request is not proof of a saved file");
      return log;
    };
    const paused = async () => {
      const i = await tick();
      await frames();
      assert.equal(await tick(), i, "The simulation advanced while paused");
      return i;
    };
    const resume = async i => {
      await el("pause").click();
      await page.waitForFunction(n => PCE.currentTrial().i > n + 20, i);
    };
    await page.goto(url);
    await verifyUI();
    await page.waitForFunction(() => window.PCE?.currentTrial?.()?.i > 0);
    assert.deepEqual(await page.evaluate(() => PCE.currentTrial().labels), ["LSTM (imitation)", "Simple rule"]);
    assert.ok(await el("save").isDisabled() && await el("log").isDisabled());
    await el("repeat").uncheck();
    await el("pause").click();
    await resume(await paused());
    await el("guide").click();
    await el("help").waitFor({ state: "visible" });
    await el("help").locator("button").click();
    await el("help").waitFor({ state: "hidden" });
    phase = "agent playback and downloads";
    await el("layout").selectOption("varied");
    await el("speed").selectOption("10");
    await el("restart").click();
    if (fast) await finish();
    await page.waitForFunction(() => PCE.currentTrial().done && !document.getElementById("log").disabled,
      null, { timeout: 22000 });
    assert.equal(downloads.length, 0);
    const agents = await exported();
    assert.equal(agents.layout, "varied");
    assert.equal(agents.metadata.keyboardSide, -1);
    assert.equal(agents.metadata.speed, 10);
    assert.equal(agents.metadata.assisted, false);
    assert.deepEqual(agents.labels, ["LSTM (imitation)", "Simple rule"]);
    assert.equal(downloads.length, 2);
    await verifyUI();
    assert.ok(await el("summaryLink").isVisible());
    await page.locator("summary").click();
    await el("clicks").uncheck();
    await frames();
    assert.equal(await el("msg").textContent(), "Trial complete.", "A hidden click was explained");
    await el("clicks").check();
    await page.locator("summary").click();

    phase = "prospective automatic downloads";
    await el("autosave").check();
    await frames();
    assert.equal(downloads.length, 2, "Auto-download must ignore earlier trials");
    await el("restart").click();
    const auto = await download(finish, "csv");
    const expected = await page.evaluate(() => PCE.currentTrial().csv());
    assert.equal(hash(auto), hash(expected), "The automatic download must represent the new trial");
    await frames();
    assert.equal(downloads.length, 3, "Only one automatic download per completion");

    phase = "keyboard focus and hidden partner";
    await el("player1").selectOption({ label: "You (keyboard)" });
    await frames();
    assert.equal(await page.evaluate(() => document.activeElement.id), "play");
    assert.ok(await el("speed").isDisabled());
    assert.equal(await el("speed").inputValue(), "1");
    assert.ok(!await el("showPartner").isChecked());
    const hidden = async () => {
      assert.doesNotMatch(await el("trialId").textContent(), /seed/i);
      assert.equal(await el("rP").textContent(), "—");
      for (const id of ["rowP", "chart", "legend", "episodes"]) {
        assert.ok(await el(id).isHidden(), id + " exposed during a blind trial");
      }
    };
    await hidden();
    // Space and arrow keys on controls must never produce avatar actions.
    const sound = await el("sound").isChecked();
    await el("sound").focus();
    await page.keyboard.press("Space");
    assert.equal(await el("sound").isChecked(), !sound);
    await page.keyboard.down("ArrowRight");
    await frames();
    await page.keyboard.up("ArrowRight");
    await frames();
    assert.ok(await page.evaluate(() => PCE.currentTrial().decisions[1].every(d => !d.click && d.move === 0)));
    // A slow host can intentionally pause the trial for an unrelated timing
    // gap. Establish a running trial before testing the independent blur case.
    if (await el("pause").textContent() === "Resume") await resume(await paused());
    await el("play").focus();
    // Dispatch tap, held direction and blur in a single task so a pending
    // input cannot accidentally be consumed by a frame before focus is lost.
    await page.evaluate(() => {
      const play = document.getElementById("play");
      for (const key of [" ", "ArrowLeft"]) {
        play.dispatchEvent(new KeyboardEvent("keydown", {key, bubbles: true, cancelable: true}));
      }
      window.dispatchEvent(new Event("blur"));
    });
    const stopped = await paused();
    assert.match(await el("keys").textContent(), /press P/);
    await el("play").focus();
    await page.keyboard.press("p");
    await page.waitForFunction(n => PCE.currentTrial().i > n + 20, stopped);
    await page.keyboard.press("p");
    assert.equal(await el("pause").textContent(), "Resume");
    await resume(await paused());
    assert.ok(await page.evaluate(() => PCE.currentTrial().decisions[1].every(d => !d.click && d.move === 0)),
      "A pending tap or held arrow survived blur");

    phase = "keyboard movement, scoring, practice and reset";
    await el("play").focus();
    await page.keyboard.down("ArrowRight");
    await page.waitForFunction(() => PCE.currentTrial().decisions[1].some(d => d.move > 0));
    await page.keyboard.up("ArrowRight");
    await page.keyboard.press("Space");
    await page.waitForFunction(() => Boolean(PCE.currentTrial().click[1]));
    await hidden();
    assert.match(await el("keys").textContent(), /First click recorded/);
    await el("showPartner").check();
    await el("assist").waitFor({ state: "visible" });
    await el("showPartner").uncheck();
    await frames();
    assert.ok(await el("assist").isVisible(), "Re-hiding a partner must preserve the practice flag");
    await hidden();
    await finish();
    await frames();
    assert.equal(downloads.length, 3, "Keyboard trials must never download automatically");
    const human = await exported();
    assert.equal(human.labels[1], "You (keyboard)");
    assert.ok(human.click[1]);
    const press = human.metadata.events.findLast(e => e.event === "keydown" && e.value === " ");
    assert.ok(press && human.click[1].i >= press.eligibleRow, "Press was assigned before dispatch");
    assert.equal(human.metadata.keyboardSide, 1);
    assert.equal(human.metadata.assisted, true);
    assert.equal(human.metadata.speed, 1);
    assert.ok(human.metadata.events.some(e => e.event === "pause" && e.value === "lost focus"));
    assert.deepEqual(human.metadata.events.filter(e => e.event === "showPartner").map(e => e.value), [true, false]);
    await el("restart").click();
    await frames();
    assert.ok(!await el("showPartner").isChecked() && await el("assist").isHidden());
    await el("showPartner").check();
    await el("restart").click();
    await frames();
    assert.ok(!await el("showPartner").isChecked() && await el("assist").isHidden());
    await hidden();
    await el("play").focus();
    await page.keyboard.press("Space");
    await page.waitForFunction(() => Boolean(PCE.currentTrial().click[1]));
    await page.keyboard.press("Enter");
    await frames();
    assert.equal(await page.evaluate(() => PCE.currentTrial().click[1]), null);
    await el("player0").selectOption({ label: "You (keyboard)" });
    assert.deepEqual(await page.evaluate(() => PCE.currentTrial().labels.map(x => x === "You (keyboard)")), [true, false]);
    await verifyUI();
    for (const width of [900, 640, 320]) {
      await page.setViewportSize({width, height: 800});
      await frames();
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        "Horizontal scrolling at " + width);
    }
    phase = "startup recovery, local agent registration and keyboard seat swaps";
    await page.setViewportSize({width: 1024, height: 768});
    await checkStarter(page);
    assert.deepEqual(requests, []);
    console.log(JSON.stringify({ browser: name, version: browser.version(), playback: fast ? "fast" : "10x",
      replayPairs: 2, downloads: downloads.length, offline: true, passed: true }));
  } catch (error) {
    console.error(name + " failed during " + phase);
    throw error;
  } finally {
    await browser.close();
  }
}

(async () => {
  for (const name of engines) {
    try { await check(name); }
    catch (error) { console.error(error); process.exitCode = 1; }
  }
})();
