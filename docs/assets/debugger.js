// The step-by-step mode of the gamified levels: shows the code, the loops and
// the full contents of every variable while debugger.py runs the program.
//
// level.js calls Debugger.create({ request, program, changes, fix, onClose })
// and opens it. It needs diff.js for highlighting the changed lines.
window.Debugger = (() => {
  const ROW = 24;                 // height of one row of data, as in debugger.css
  const MAX_HEIGHT = 8000000;     // browsers can't lay out much taller elements
  const TICK_MS = 600;            // pause between two steps of the loop player

  const number = (n) => n.toLocaleString("en-US");
  const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  // Create an element: el("div.a.b", { title: "x" }, "text", child, ...)
  function el(spec, props = {}, ...children) {
    const [tag, ...classes] = spec.split(".");
    const node = document.createElement(tag);
    node.className = classes.join(" ");
    Object.assign(node, props);
    node.append(...children.filter((c) => c !== null && c !== undefined));
    return node;
  }

  function create({ request, program, changes, fix, onClose }) {
    let state = null, source = null, history = [];
    let busy = false, stopping = false, playing = false, speed = 1, session = 0;
    let selected = null;          // { frame, name, path } of the variable on show
    let follow = true;
    let edited = false;           // was a bug fixed in this view?

    // ---------- Page ----------

    const button = (text, title, onclick, cls = "") => el("button" + cls, { textContent: text, title, onclick });
    const ui = {
      back: button("← Back", "Undo the last step", goBack),
      step: button("Step →", "Run one line. Goes inside your own functions.", () => act("step"), ".primary"),
      over: button("Step over", "Run one line without going inside your own functions", () => act("over", { depth: state.frames.length })),
      end: button("Run to the end", "Run everything that is left", () => act("end")),
      stop: button("❚❚ Pause", "Stop here and look around", () => { stopping = true; playing = false; }),
      fix: button("🔧 Fix a bug", "Fix the next bug for me, show what changed and run until there", fixBug),
      fixed: el("div.dbg-fixed", { hidden: true, role: "status" }),
      status: el("span.status", { role: "status" }),
      code: el("div.dbg-code"),
      out: el("pre.dbg-out"),
      loops: el("div"),
      vars: el("div.dbg-vars"),
      crumbs: el("div.dbg-crumbs"),
      about: el("span.dbg-about"),
      find: el("input", { type: "search", placeholder: "Find, e.g. 'my'", ariaLabel: "Find in this variable" }),
      go: el("input", { type: "number", min: 0, placeholder: "Go to #", ariaLabel: "Go to position" }),
      follow: el("input", { type: "checkbox", checked: true }),
      view: el("div.dbg-view", { tabIndex: 0, ariaLabel: "Contents of the variable" }),
      space: el("div.dbg-space"),
    };
    ui.view.append(ui.space);
    const root = el("section.dbg", { hidden: true, ariaLabel: "Step through the code" },
      el("div.card.dbg-bar", {},
        button("✕ Back to the editor", "Close this view and edit the code", close),
        button("↺ Restart", "Start again from the first line", () => start()),
        el("span.dbg-gap"), ui.back, ui.step, ui.over, ui.end, fix && ui.fix, ui.stop, ui.status),
      el("div.dbg-grid", {},
        el("div", {},
          el("div.card.dbg-panel", {}, el("h2", {}, "Code"),
            el("p.dbg-tip", {}, "The highlighted line runs next. Click any line to run until it."), ui.fixed, ui.code),
          el("div.card.dbg-panel", {}, el("h2", {}, "Output so far"), ui.out)),
        el("div", {},
          ui.loops,
          el("div.card.dbg-panel", {}, el("h2", {}, "Variables"), ui.vars),
          el("div.card.dbg-panel", {},
            el("div.dbg-view-head", {}, ui.crumbs, ui.about),
            el("div.dbg-view-tools", {}, ui.find, ui.go,
              el("label", { title: "Show the variable that the last step changed" }, ui.follow, " Follow changes")),
            ui.view))));
    document.querySelector("main").before(root);

    // ---------- Running ----------

    // Send a request and keep the program going until it pauses.
    async function drive(first) {
      const mine = session;
      busy = true;
      stopping = false;
      const slow = setTimeout(() => root.classList.add("busy"), 200);
      try {
        let reply = await request(first);
        while (reply.running && mine === session) {
          ui.status.textContent = `Running… ${number(reply.count)} steps`;
          reply = await request({ action: stopping ? "pause" : "continue" });
        }
        if (mine !== session) return false;
        state = reply.state;
        render();
        return true;
      } catch (e) {
        if (mine === session) {
          state = null;
          playing = false;
          ui.status.textContent = e.message;
        }
        return false;
      } finally {
        clearTimeout(slow);
        if (mine === session) {
          busy = false;
          root.classList.remove("busy");
          updateButtons();
        }
      }
    }

    async function act(name, args = {}, remember = true) {
      if (busy || !state) return false;
      if (remember) {
        playing = false;
        history.push(state.count);
      }
      return drive({ action: "command", name, args });
    }

    function goBack() {
      playing = false;
      if (busy || !history.length) return;
      act("goto", { count: history.pop() }, false);
    }

    async function start() {
      // A run that is still going has to answer before the next one can start.
      stopping = true;
      playing = false;
      session++;
      while (pending) await pause(20);
      history = [];
      follow = ui.follow.checked = true;
      selected = { frame: 0, name: "text", path: [] };
      source = program();
      drawCode();
      ui.status.textContent = "Starting…";
      await drive({ action: "start", args: source });
    }

    // One request at a time: the worker answers them in order.
    let pending = null;
    const send = request;
    request = async (r) => {
      while (pending) await pending.catch(() => {});
      pending = send(r);
      try { return await pending; } finally { pending = null; }
    };

    async function open() {
      document.body.classList.add("debugging");
      root.hidden = false;
      edited = false;
      ui.fixed.hidden = true;
      scrollTo(0, 0);
      await start();
      ui.step.focus({ preventScroll: true });
    }

    function close() {
      session++;
      playing = busy = false;
      root.hidden = true;
      root.classList.remove("busy");
      document.body.classList.remove("debugging");
      onClose(edited);
    }

    // Fix one bug, start again, and stop where the code has changed.
    async function fixBug() {
      if (busy) return;
      playing = false;
      const done = fix();
      if (!done) return;
      ui.fixed.textContent = done.text;
      ui.fixed.hidden = false;
      if (done.line === null) return;
      edited = true;
      await start();
      await act("line", { file: 0, line: done.line });
    }

    async function play(loop) {
      if (playing) { playing = false; render(); return; }
      if (busy) return;
      playing = true;
      history.push(state.count);
      while (playing) {
        const going = await act("iterate", { loop: loop.id, depth: loop.depth, times: speed }, false);
        const inside = going && state.frames.some((f) => f.loops.some((l) => l.id === loop.id && l.depth === loop.depth));
        if (!inside || state.finished) playing = false;
        if (playing) await pause(TICK_MS);
      }
      if (state && !busy) render();
    }

    // ---------- Code ----------

    function drawCode() {
      ui.code.innerHTML = "";
      [["Your code", source.code], ["🔒 Output code", source.output_code]].forEach(([title, code], file) => {
        ui.code.append(el("div.dbg-file", {}, title));
        const fresh = new Map(), gone = new Map();
        if (file === 0) {
          for (const change of changes()) {
            gone.set(change.line, change.removed);
            change.added.forEach((line, i) => fresh.set(change.line + i, line));
          }
        }
        const removed = (at) => (gone.get(at) || []).forEach((text) => {
          ui.code.append(el("div.dbg-gone", { title: "This was in the starter code" }, el("span.no", {}, "−"), el("span.src", {}, text || " ")));
        });
        const lines = code.replace(/\n$/, "").split("\n");
        lines.forEach((text, i) => {
          removed(i + 1);
          const line = el("div.dbg-line", { title: "Run until this line" },
            el("span.no", {}, String(i + 1)), el("span.src", {}, text || " "), el("span.note"));
          if (fresh.has(i + 1)) {
            line.classList.add("fresh");
            const src = line.querySelector(".src");
            src.textContent = "";
            CodeDiff.mark(src, fresh.get(i + 1));
          }
          line.dataset.at = `${file}:${i + 1}`;
          line.addEventListener("click", () => {
            if (!getSelection().toString()) act("line", { file, line: i + 1 });
          });
          ui.code.append(line);
        });
        removed(lines.length + 1);
      });
    }

    const lineEl = (file, line) => ui.code.querySelector(`[data-at="${file}:${line}"]`);

    function renderCode() {
      ui.code.querySelectorAll(".dbg-line").forEach((l) => {
        l.classList.remove("now", "caller", "in-loop", "failed");
        l.querySelector(".note").textContent = "";
      });
      state.frames.slice(0, -1).forEach((f) => { if (f.line) lineEl(f.file, f.line)?.classList.add("caller"); });
      const loops = state.frames.flatMap((f) => f.loops);
      loops.forEach((loop) => {
        for (let n = loop.first; n <= loop.last; n++) lineEl(loop.file, n)?.classList.add("in-loop");
        if (loop.started && loop.values.length) {
          lineEl(loop.file, loop.line).querySelector(".note").textContent = loop.values.map((v) => `${v.name} = ${v.t}`).join(", ");
        }
      });
      state.notes.forEach((n) => { lineEl(n.file, n.line).querySelector(".note").textContent = n.t; });
      const now = state.line && lineEl(state.file, state.line);
      if (now) {
        now.classList.add(state.error ? "failed" : "now");
        // Scroll only the code panel, never the page.
        const top = now.offsetTop - ui.code.offsetTop;
        if (top < ui.code.scrollTop + 30 || top > ui.code.scrollTop + ui.code.clientHeight - 60) {
          ui.code.scrollTop = top - ui.code.clientHeight / 3;
        }
      }
    }

    // ---------- Loops ----------

    function loopCard(loop) {
      const known = loop.total !== null;
      const args = { loop: loop.id, depth: loop.depth };
      const count = !loop.started ? "about to start"
        : `${number(loop.done)}${known ? " of " + number(loop.total) : ""} ${loop.done === 1 && !known ? "turn" : "turns"} done`;
      const card = el("div.card.dbg-panel.dbg-loop", {},
        el("div.dbg-loop-head", {}, el("h2", {}, `Loop on line ${loop.line}`),
          el("code", {}, loop.kind === "for" ? `for ${loop.names} in ${loop.source}` : `while ${loop.source}`),
          el("strong", {}, count)));

      if (loop.items.length) {
        const strip = el("div.dbg-strip");
        if (loop.start > 0) strip.append(el("span.dbg-more", {}, "…"));
        loop.items.forEach((text, i) => {
          const at = loop.start + i;
          strip.append(el("span.dbg-item" + (at < loop.done ? ".done" : "") + (at === loop.index ? ".here" : ""),
            { title: `item ${number(at)}` }, text));
        });
        if (known && loop.start + loop.items.length < loop.total) strip.append(el("span.dbg-more", {}, "…"));
        card.append(strip);
      }

      if (known && loop.total > 0) {
        const slider = el("input.dbg-slider", { type: "range", min: 0, max: loop.total, value: loop.done, ariaLabel: "Turns of the loop done" });
        slider.addEventListener("input", () => { card.querySelector("strong").textContent = `go to ${number(+slider.value)} of ${number(loop.total)}`; });
        slider.addEventListener("change", () => act("seek", { ...args, done: +slider.value }));
        card.append(slider);
      }

      const speeds = el("select", { ariaLabel: "Turns at a time", onchange: () => { speed = +speeds.value; } },
        ...[1, 10, 100, 1000, 10000, 100000].map((n) => el("option", { value: n, selected: n === speed }, `${number(n)} at a time`)));
      card.append(el("div.dbg-loop-tools", {},
        button("Next turn", "Finish this turn of the loop (as many turns as chosen on the right)", () => act("iterate", { ...args, times: speed })),
        button(playing ? "❚❚ Pause" : "▶ Play", "Keep going turn by turn", () => play(loop), ".dbg-play"),
        speeds,
        button("Finish the loop", "Run all the turns that are left", () => act("iterate", { ...args, times: null }))));
      return card;
    }

    function renderLoops() {
      const focused = ui.loops.contains(document.activeElement)
        ? [...ui.loops.querySelectorAll("button, select, input")].indexOf(document.activeElement) : -1;
      ui.loops.innerHTML = "";
      // The innermost loop comes first: it is the one that is moving.
      state.frames.flatMap((f) => f.loops).reverse().forEach((loop) => ui.loops.append(loopCard(loop)));
      if (focused >= 0) ui.loops.querySelectorAll("button, select, input")[focused]?.focus({ preventScroll: true });
    }

    // ---------- Variables ----------

    const lengthText = (v) => v.len === null ? v.type
      : `${v.type} · ${number(v.len)} ${v.type === "str" ? "character" : "item"}${v.len === 1 ? "" : "s"}`;

    function renderVars() {
      ui.vars.innerHTML = "";
      state.frames.map((f, i) => [f, i]).reverse().forEach(([frame, i]) => {
        if (state.frames.length > 1) {
          const head = el("div.dbg-frame", {}, frame.name ? `Inside ${frame.name}()` : "Main program");
          if (i === state.frames.length - 1 && i > 0 && !state.finished) {
            head.append(button("Finish the function", "Run until the function returns", () => act("out", { depth: i + 1 })));
          }
          ui.vars.append(head);
        }
        if (!frame.vars.length) ui.vars.append(el("div.dbg-tip", {}, "No variables yet"));
        frame.vars.forEach((v) => {
          const changed = state.changes.some((c) => c.frame === i && c.name === v.name);
          const on = selected && selected.frame === i && selected.name === v.name;
          ui.vars.append(el("button.dbg-var" + (changed ? ".changed" : "") + (on ? ".on" : ""), {
            title: "Show everything in " + v.name,
            onclick: () => {
              follow = ui.follow.checked = false;
              select({ frame: i, name: v.name, path: [] });
            },
          }, el("span.name", {}, v.name), el("span.type", {}, lengthText(v)), el("span.value", {}, v.t)));
        });
      });
    }

    // ---------- The full contents of one variable ----------

    // Only the rows on screen exist in the page. The rest is asked for from
    // Python while scrolling, so even a million items can be looked through.
    let data = null, marked = null, loading = false, again = false;

    const same = (a, b) => a && b && a.frame === b.frame && a.name === b.name && a.path.join() === b.path.join();

    function select(next, mark = null) {
      const moved = !same(selected, next);
      selected = next;
      marked = mark;
      if (moved) {
        data = null;
        ui.view.scrollTop = 0;
        ui.find.value = ui.go.value = "";
      }
      renderVars();
      return loadView().then(() => mark !== null && reveal(mark));
    }

    // With very many rows the scroll bar covers them all on a smaller scale.
    const height = () => Math.min(data.rows * ROW, MAX_HEIGHT);
    function firstRow() {
      if (!data) return 0;
      const room = ui.view.clientHeight, hidden = Math.max(0, data.rows - Math.floor(room / ROW));
      if (data.rows * ROW <= MAX_HEIGHT) return Math.min(hidden, Math.floor(ui.view.scrollTop / ROW));
      return Math.round(hidden * ui.view.scrollTop / Math.max(1, height() - room));
    }

    const width = () => Math.max(20, Math.floor((ui.view.clientWidth - 90) / 7.9));

    async function loadView() {
      if (loading) { again = true; return; }
      loading = true;
      try {
        do {
          again = false;
          if (!state || !selected || busy) break;
          const target = selected, mine = session;
          const rows = Math.ceil(ui.view.clientHeight / ROW) + 1;
          const { result } = await request({ action: "view", args: { ...target, start: firstRow(), rows, width: width() } });
          if (mine !== session) break;
          if (!same(target, selected)) { again = true; continue; }
          if (result.gone) {
            data = null;
            ui.space.innerHTML = "";
            ui.space.style.height = "0";
            ui.crumbs.textContent = target.name;
            ui.about.textContent = "does not exist at this step";
            continue;
          }
          const shrunk = data && data.rows > result.rows;
          data = result;
          drawView();
          if (shrunk && result.start > firstRow()) again = true;
        } while (again);
      } catch (e) {
        ui.about.textContent = e.message;
      } finally {
        loading = false;
      }
    }

    const step = (path, i) => ({ ...selected, path: [...path, i] });

    function cell(c, position) {
      const node = el((c.open ? "button" : "span") + ".dbg-cell" + (position === marked ? ".mark" : ""), { title: `item ${number(position)}` }, c.t);
      if (c.open) {
        node.title = "Open to see it in full";
        node.addEventListener("click", () => {
          follow = ui.follow.checked = false;
          select(step(selected.path, position));
        });
      }
      return node;
    }

    function drawView() {
      ui.crumbs.innerHTML = "";
      ui.crumbs.append(el("button", { onclick: () => select({ ...selected, path: [] }) }, selected.name));
      data.labels.forEach((label, i) => {
        ui.crumbs.append(" › ", el("button", { onclick: () => select({ ...selected, path: selected.path.slice(0, i + 1) }) }, label));
      });
      ui.about.textContent = lengthText(data);
      ui.find.disabled = ui.go.disabled = data.kind === "value";

      const rows = [];
      if (data.kind === "value") {
        ui.space.style.height = "auto";
        ui.space.replaceChildren(el("pre.dbg-value", {}, data.text));
        return;
      }
      ui.space.style.height = height() + "px";
      if (data.kind === "text") {
        data.lines.forEach(([at, text]) => {
          const ends = text.endsWith("\n"), body = ends ? text.slice(0, -1) : text;
          const row = el("div.dbg-row.text", {}, el("span.no", {}, number(at)));
          const inner = el("span.txt");
          const hit = marked !== null && marked.from !== undefined ? marked : null;
          if (hit && hit.from < at + body.length && hit.to > at) {
            const a = Math.max(0, hit.from - at), b = Math.min(body.length, hit.to - at);
            inner.append(body.slice(0, a), el("mark", {}, body.slice(a, b)), body.slice(b));
          } else {
            inner.append(body);
          }
          if (ends) inner.append(el("span.nl", { title: "line break: \\n" }, "↵"));
          row.append(inner);
          rows.push(row);
        });
      } else if (data.kind === "map") {
        data.cells.forEach(([key, value], i) => {
          const at = data.start + i;
          // Opening a key would open its value, so keys are never buttons.
          rows.push(el("div.dbg-row.map" + (at === marked ? ".mark" : ""), {},
            el("span.no", {}, number(at)), el("span.dbg-cell.key", { title: key.t }, key.t), cell(value, at)));
        });
      } else {
        for (let i = 0; i < data.cells.length; i += data.perRow) {
          const at = data.start * data.perRow + i;
          const row = el("div.dbg-row.list", {}, el("span.no", {}, number(at)));
          row.style.setProperty("--per-row", data.perRow);
          data.cells.slice(i, i + data.perRow).forEach((c, k) => row.append(cell(c, at + k)));
          rows.push(row);
        }
      }
      if (!rows.length) rows.push(el("div.dbg-row.dbg-tip", {}, "empty"));
      // Rows sit where the scroll bar is, which works at any scale.
      const scaled = data.rows * ROW > MAX_HEIGHT;
      const block = el("div.dbg-block", {}, ...rows);
      block.style.top = (scaled ? Math.min(ui.view.scrollTop, height() - rows.length * ROW) : data.start * ROW) + "px";
      ui.space.replaceChildren(block);
    }

    // Scroll to an item (or to a character of a string) and highlight it.
    async function reveal(mark) {
      if (!data || mark === null) return;
      marked = mark;
      let row;
      if (data.kind === "text") {
        row = (await request({ action: "row_of", args: { ...selected, position: mark.from } })).result;
      } else {
        row = Math.floor(mark / data.perRow);
      }
      if (!data) return;
      const visible = Math.floor(ui.view.clientHeight / ROW) - 1, first = firstRow();
      if (row < first || row >= first + visible) {
        const to = Math.max(0, row - Math.floor(visible / 2));
        ui.view.scrollTop = data.rows * ROW <= MAX_HEIGHT ? to * ROW
          : to / Math.max(1, data.rows - visible - 1) * (height() - ui.view.clientHeight);
      }
      await loadView();
    }

    let lastFound = -1;
    ui.find.addEventListener("input", () => { lastFound = -1; });
    ui.find.addEventListener("keydown", async (e) => {
      if (e.key !== "Enter" || !ui.find.value || !data || busy) return;
      const query = ui.find.value;
      const { result: at } = await request({ action: "find", args: { ...selected, query, start: lastFound + 1 } });
      ui.about.textContent = at < 0 ? "not found" : lengthText(data);
      if (at < 0) return;
      lastFound = at;
      follow = ui.follow.checked = false;
      reveal(data.kind === "text" ? { from: at, to: at + query.length } : at);
    });
    ui.go.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || ui.go.value === "" || !data || busy || !data.len) return;
      const at = Math.max(0, Math.min(data.len - 1, Math.floor(+ui.go.value)));
      follow = ui.follow.checked = false;
      reveal(data.kind === "text" ? { from: at, to: at + 1 } : at);
    });
    ui.follow.addEventListener("change", () => {
      follow = ui.follow.checked;
      if (follow && state) render();
    });
    ui.view.addEventListener("scroll", () => { if (data) loadView(); });
    addEventListener("resize", () => { if (!root.hidden && data) loadView(); });

    // ---------- Everything together ----------

    function updateButtons() {
      const over = !state || state.finished;
      ui.step.disabled = ui.over.disabled = ui.end.disabled = over;
      ui.back.disabled = !state || !history.length;
    }

    function render() {
      updateButtons();
      ui.status.textContent = state.error ? "Stopped by an error" : state.finished ? "Finished" : `Step ${number(state.count)}`;
      renderCode();
      renderLoops();
      ui.out.textContent = state.out + (state.cut ? "\n… output cut" : "") || (state.error ? "" : "Nothing printed yet.");
      if (state.error) ui.out.append(el("span.err", {}, (state.out && !state.out.endsWith("\n") ? "\n" : "") + state.error));
      ui.out.scrollTop = ui.out.scrollHeight;

      // Show the variable that has just changed. Small values are readable in
      // the list already, so only the big ones take over the data view.
      let mark = null, next = selected;
      const size = (c) => state.frames[c.frame].vars.find((v) => v.name === c.name);
      const big = (v) => v && v.len !== null && (v.type !== "str" || v.len > 60);
      if (follow) {
        const change = [...state.changes].reverse().find((c) => big(size(c)));
        if (change) next = { frame: change.frame, name: change.name, path: [] };
      }
      // After going back, the variable on show may not exist yet.
      if (!state.frames[next.frame]?.vars.some((v) => v.name === next.name)) next = { frame: 0, name: "text", path: [] };
      const change = state.changes.find((c) => c.frame === next.frame && c.name === next.name);
      if (change && change.position !== null && !next.path.length && size(change).type !== "str") mark = change.position;
      // The rows are loaded once this step is over and the worker is free.
      const mine = session;
      setTimeout(() => { if (mine === session && !busy) select(next, follow ? mark : null); });
    }

    return { open };
  }

  return { create };
})();
