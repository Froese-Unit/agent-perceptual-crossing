"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {join} = require("node:path");
const {tmpdir} = require("node:os");
const {spawnSync} = require("node:child_process");
const {createHash} = require("node:crypto");

test("build lists a registered agent, skips private exports and notices changes", t => {
  const base = join(__dirname, "..");
  const dir = fs.mkdtempSync(join(tmpdir(), "PCE manifest "));
  t.after(() => fs.rmSync(dir, {recursive:true, force:true}));
  const read = file => fs.readFileSync(join(dir, file), "utf8");
  const write = (file, text) => fs.writeFileSync(join(dir, file), text);
  for (const child of ["scripts", "agents", "src"]) fs.mkdirSync(join(dir, child));
  require("../src/build.js");
  for (const file of ["scripts/manifest.cjs", ...Object.keys(globalThis.PCE_BUILD.sha256)]) {
    fs.copyFileSync(join(base, file), join(dir, file));
  }
  const run = (...args) => spawnSync(process.execPath, ["scripts/manifest.cjs", ...args], {cwd:dir}).status;
  const code = "throw Error('must never execute an agent while hashing');";
  write("agents/local.js", code);
  write("agents/private.js", code);
  write("index.html", read("index.html") + '\n<script src="agents/local.js"></script>\n' +
    '<!-- <script src="agents/private.js"></script> -->');
  assert.equal(run(), 0);
  assert.equal(run("--check"), 0);
  const record = read("src/build.js");
  assert.ok(record.includes("agents/local.js"));
  assert.ok(record.includes(createHash("sha256").update(code).digest("hex")));
  assert.ok(!record.includes("private.js"));
  write("agents/local.js", code + "\n");
  assert.notEqual(run("--check"), 0);
  write("index.html", read("index.html") + '<script src="agents/../index.html"></script>');
  assert.notEqual(run(), 0);
});
