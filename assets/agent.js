// Tabular Q-learning in a small grid world.
// The agent starts bottom-left and learns the shortest path to the orange goal.
// Cell color shows the learned state value V(s) = max_a Q(s, a); faint arrows show the greedy policy.
(function () {
  const canvas = document.getElementById("grid");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const status = document.getElementById("agent-status");

  const COLS = 8, ROWS = 6, W = 400, H = 300, CELL = W / COLS;
  const START = [0, ROWS - 1];
  const WALLS = new Set(["2,1", "2,2", "2,3", "5,2", "5,3", "5,4", "5,5", "3,4", "6,1"]);
  const ACTIONS = [[0, -1], [1, 0], [0, 1], [-1, 0]]; // up, right, down, left
  const ALPHA = 0.5, GAMMA = 0.92, EPS_MIN = 0.03, EPS_DECAY = 0.88, MAX_STEPS = 250;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let goal = [COLS - 1, 0];
  let Q, eps, episode, steps, pos, greedyRuns, lastSteps;

  const key = (x, y) => x + "," + y;
  const isWall = (x, y) => WALLS.has(key(x, y));
  const idx = (x, y) => y * COLS + x;
  const V = (x, y) => Math.max(...Q[idx(x, y)]);

  function reset() {
    Q = Array.from({ length: COLS * ROWS }, () => [0, 0, 0, 0]);
    eps = 1; episode = 1; steps = 0; greedyRuns = 0; lastSteps = null;
    pos = START.slice();
  }

  function move([x, y], a) {
    const nx = x + ACTIONS[a][0], ny = y + ACTIONS[a][1];
    if (nx < 0 || ny < 0 || nx >= COLS || ny >= ROWS || isWall(nx, ny)) return [x, y];
    return [nx, ny];
  }

  function greedy(q) {
    const m = Math.max(...q);
    const best = [0, 1, 2, 3].filter(a => q[a] === m);
    return best[Math.floor(Math.random() * best.length)];
  }

  // One environment step + Q update. Returns true when the episode ends.
  function step() {
    const s = idx(...pos);
    const a = Math.random() < eps ? Math.floor(Math.random() * 4) : greedy(Q[s]);
    const next = move(pos, a);
    const done = next[0] === goal[0] && next[1] === goal[1];
    const r = done ? 1 : 0;
    const target = done ? r : r + GAMMA * Math.max(...Q[idx(...next)]);
    Q[s][a] += ALPHA * (target - Q[s][a]);
    pos = next; steps++;
    if (done || steps >= MAX_STEPS) { endEpisode(done); return true; }
    return false;
  }

  function endEpisode(reached) {
    lastSteps = reached ? steps : null;
    if (eps <= EPS_MIN) greedyRuns++;
    eps = Math.max(EPS_MIN, eps * EPS_DECAY);
    episode++; steps = 0; pos = START.slice();
    updateStatus();
  }

  function updateStatus() {
    if (!status) return;
    const last = lastSteps === null ? "" : `, reached the goal in ${lastSteps} steps`;
    status.textContent = `Episode ${episode}${last}. Exploring ${Math.round(eps * 100)}%.`;
  }

  // Color: deep navy (unknown / low value) through to Knicks orange (high value)
  function mix(t) {
    const a = [16, 30, 70], b = [245, 132, 38];
    const c = a.map((v, i) => Math.round(v + (b[i] - v) * t));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    for (let y = 0; y < ROWS; y++) {
      for (let x = 0; x < COLS; x++) {
        const px = x * CELL, py = y * CELL;
        if (isWall(x, y)) {
          ctx.fillStyle = "rgba(200, 210, 235, 0.22)";
          ctx.fillRect(px + 2, py + 2, CELL - 4, CELL - 4);
          continue;
        }
        const v = V(x, y);
        ctx.fillStyle = mix(Math.pow(Math.min(1, v), 0.6));
        ctx.globalAlpha = 0.25 + 0.75 * Math.min(1, v * 1.4);
        ctx.fillRect(px + 2, py + 2, CELL - 4, CELL - 4);
        ctx.globalAlpha = 1;
        if (v > 0.02 && !(x === goal[0] && y === goal[1])) drawArrow(px, py, greedyStable(Q[idx(x, y)]));
      }
    }
    // goal
    const gx = goal[0] * CELL + CELL / 2, gy = goal[1] * CELL + CELL / 2;
    ctx.fillStyle = "#f58426";
    ctx.fillRect(goal[0] * CELL + 2, goal[1] * CELL + 2, CELL - 4, CELL - 4);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(gx, gy, CELL * 0.18, 0, Math.PI * 2); ctx.stroke();
    // start marker
    ctx.strokeStyle = "rgba(255,255,255,0.35)"; ctx.lineWidth = 1.5;
    ctx.strokeRect(START[0] * CELL + 6, START[1] * CELL + 6, CELL - 12, CELL - 12);
    // agent
    ctx.fillStyle = "#fff";
    ctx.beginPath();
    ctx.arc(pos[0] * CELL + CELL / 2, pos[1] * CELL + CELL / 2, CELL * 0.2, 0, Math.PI * 2);
    ctx.fill();
  }

  function greedyStable(q) { let b = 0; for (let a = 1; a < 4; a++) if (q[a] > q[b]) b = a; return b; }

  function drawArrow(px, py, a) {
    const cx = px + CELL / 2, cy = py + CELL / 2, L = CELL * 0.16;
    const [dx, dy] = ACTIONS[a];
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(Math.atan2(dy, dx));
    ctx.strokeStyle = "rgba(255,255,255,0.55)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(-L, 0); ctx.lineTo(L, 0);
    ctx.moveTo(L - 5, -4); ctx.lineTo(L, 0); ctx.lineTo(L - 5, 4);
    ctx.stroke();
    ctx.restore();
  }

  function setupDPR() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = W * dpr; canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function trainInstantly() {
    while (greedyRuns < 5 && episode < 400) step();
    pos = START.slice();
    draw();
  }

  // Animation loop: fast while exploring, walking pace once the policy is learned.
  let running = true, last = 0, acc = 0;
  function loop(t) {
    if (!running) return;
    const dt = Math.min(100, t - (last || t)); last = t;
    const interval = 1.5 + 95 * Math.pow(1 - eps, 4); // ms per env step
    acc += dt;
    let n = 0;
    while (acc >= interval && n++ < 60) {
      acc -= interval;
      step();
      if (greedyRuns >= 6) { randomGoal(); acc = 0; break; }
    }
    if (n >= 60) acc = 0;
    draw();
    requestAnimationFrame(loop);
  }

  function randomGoal() {
    let x, y;
    do { x = Math.floor(Math.random() * COLS); y = Math.floor(Math.random() * ROWS); }
    while (isWall(x, y) || (x === START[0] && y === START[1]) || (x + (ROWS - 1 - y) < 5));
    goal = [x, y];
    reset(); updateStatus();
  }

  canvas.addEventListener("click", e => {
    const r = canvas.getBoundingClientRect();
    const x = Math.floor((e.clientX - r.left) / r.width * COLS);
    const y = Math.floor((e.clientY - r.top) / r.height * ROWS);
    if (isWall(x, y) || (x === START[0] && y === START[1])) return;
    goal = [x, y];
    reset(); updateStatus();
    if (reduceMotion) trainInstantly();
  });

  setupDPR();
  reset();
  updateStatus();

  if (reduceMotion) { trainInstantly(); return; }

  // Pause when off screen or the tab is hidden.
  const resume = () => { if (!running) { running = true; last = 0; requestAnimationFrame(loop); } };
  const pause = () => { running = false; };
  let visible = true;
  new IntersectionObserver(([en]) => {
    visible = en.isIntersecting;
    visible && !document.hidden ? resume() : pause();
  }).observe(canvas);
  document.addEventListener("visibilitychange", () => (document.hidden || !visible) ? pause() : resume());
  requestAnimationFrame(loop);
})();
