// Copy to agents/my_agent.js, edit the three marked sections and register the
// file in index.html. Read docs/agents.md before running other people's scripts.
// This template starts as a stationary control. Try changing SPEED to 2.
(function () {
  "use strict";

  // 1. Pick a unique name and set your parameters or model weights here.
  const NAME = "My agent";
  const SPEED = 0;   // ring units per 20 ms

  PCE.addAgent(NAME, function (moveSeed, options) {
    // 2. Start fresh for each player in each trial. Keep memory in this closure.
    const movement = PCE.random(moveSeed, options);
    const direction = movement() < 0.5 ? -1 : 1;
    let previousBuzz = 0;

    // 3. Return one finite move and one boolean click at every decision.
    // moved is the last applied displacement, buzz the recent contact fraction.
    return function step(moved, buzz) {
      const move = direction * SPEED;
      const click = SPEED > 0 && buzz > 0 && previousBuzz === 0;
      previousBuzz = buzz;
      return { move, click };
    };
  }, "Template: set SPEED above zero to move and click on contact onset.");
})();
