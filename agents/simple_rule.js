// PCE agent "Simple rule": the smallest working agent.
// It walks at a steady speed and turns back whenever it loses contact, so it keeps crossing
// whatever it found. After the third crossing it clicks. It cannot tell the partner from a fixed object.
PCE.addAgent("Simple rule", function (seed, options) {
  let direction = PCE.random(seed, options)() < 0.5 ? -1 : 1;
  let touching = false;
  let crossings = 0;

  return function step(moved, buzz) {
    const lostContact = touching && buzz === 0;
    if (lostContact) { direction = -direction; crossings++; }
    touching = buzz > 0;
    return { move: 3 * direction, click: lostContact && crossings === 3 };
  };
}, "Rule: turns back after every contact, clicks after the third one");
