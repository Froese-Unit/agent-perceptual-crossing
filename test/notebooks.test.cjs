// Keep the distribution check independent of Python and the training stack.
"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");

test("both distributed notebooks are clean, unexecuted sources", () => {
  for (const name of ["1_preprocessing.ipynb", "2_training.ipynb"]) {
    const book = JSON.parse(readFileSync(join(__dirname, "..", "training", name), "utf8"));
    const code = book.cells.filter(c => c.cell_type === "code");
    assert.ok(code.length, name);
    assert.ok(!book.metadata.widgets, name + " includes widget state");
    for (const cell of code) {
      const message = name + ": clear all outputs and execution counts before sharing";
      // Do not echo even a fragment of an unexpected output in test logs.
      assert.ok(Array.isArray(cell.outputs) && cell.outputs.length === 0, message);
      assert.ok(cell.execution_count === null, message);
    }
  }
});
