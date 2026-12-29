// Shared runtime for the gamified levels.
//
// A level page provides the markup (ids: code, out, run, reset, status, locked,
// check-list, score, bar, win, and the <script type="text/plain"> blocks
// #starter and #output-code) and calls:
//
//   Level.start({
//     dataUrl, dataBytes, dataName, storageKey, timeLimitMs,
//     parsePy,  // Python source of parse(printed) -> dict, read by the checks
//     checks,   // [{ q, got(result), pass(result), hint }]
//     fixes,    // [{ bad, good, why }]: the planted bugs, for "Fix a bug"
//     keepPassed,  // true: a check that has passed stays green, so learners can
//                  // go on trying other things
//     onPass,      // called after every run in which all checks are green
//     onChange,    // called whenever the learner's code changes, and when its
//                  // variables are lost because Python was restarted
//     packages: ["numpy"],   // Python packages to load
//     files: { "name.npz": url },   // files to download, so Python can open them by name
//     keepVariables,  // true: keep the variables of the last run without errors
//                     // for Level.callCode
//   });
//
// A page may also have a <script type="text/plain"> block #model with locked
// code (shown in #model-code). It runs once, before everything else, and the
// learner's code starts with its variables and functions. The page can use
// them too:
//
//   await Level.call("next_probs('Joey', 1.0)[:5]")   // the value, via JSON
//
// Level.callCode(expression) does the same with the variables of the learner's
// last run. It needs keepVariables.
//
// If debugger.js is loaded too, the toolbar gets a "Step through" button.
//
//   Level.demo(async ({ sleep, caption, alive, reduced }) => { ... });
//
// Python runs in a Web Worker with Pyodide (CPython compiled to WebAssembly).
// The worker loads Python once and is reused for every run. If the code runs
// too long, the page kills the worker and starts a fresh one.
window.Level = (() => {
  const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
  const MAX_LINES = 2000;
  const DEBUGGER_PY_URL = new URL("debugger.py", document.currentScript.src).href;

  // Show values the way Python's repr() would. Arrays are shown as tuples.
  const repr = (v) => typeof v === "string"
    ? "'" + v.replace(/\\/g, "\\\\").replace(/'/g, "\\'").replace(/\n/g, "\\n").replace(/\t/g, "\\t") + "'"
    : Array.isArray(v) ? "(" + v.map(repr).join(", ") + ")"
    : v === null || v === undefined ? "None" : String(v);

  // Runs the learner's code, then the locked output code, and reads the
  // answers back from what the output code printed with the level's parse().
  const RUNNER_PY = `
import ast, json, linecache, sys, traceback

FILE, OUTPUT_FILE = "<your code>", "<output code>"

class Capture:
    def __init__(self, limit, tee=None):
        self.parts, self.lines, self.limit, self.cut, self.tee = [], 0, limit, False, tee
    def write(self, s):
        if self.tee:
            self.tee.write(s)
        if self.cut:
            return len(s)
        self.lines += s.count("\\n")
        if self.lines >= self.limit:
            self.cut = True
        self.parts.append(s)
        return len(s)
    def flush(self):
        pass

# Helpers for the levels' parse() functions.
def number(s):
    s = s.strip()
    try:
        return int(s)
    except ValueError:
        return s

def literal(s):
    try:
        return ast.literal_eval(s.strip())
    except (ValueError, SyntaxError):
        return s.strip()

def execute(code, filename, ns):
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    try:
        exec(compile(code, filename, "exec"), ns)
    except BaseException as e:
        tb = traceback.TracebackException.from_exception(e)
        tb.stack = traceback.StackSummary.from_list([f for f in tb.stack if f.filename in (FILE, OUTPUT_FILE)])
        return "".join(tb.format()).rstrip()
    return None

model = {}   # the variables of the level's locked model code

def prepare(source, text):
    global model
    model = {}   # free the old variables first
    ns = {"__name__": "__main__", "text": text}
    exec(compile(source, "<model>", "exec"), ns)
    model = ns

learner = {}   # the variables of the learner's last run, with keepVariables

def run(code, output_code, text, limit, keep=False):
    global learner
    learner = {}   # free the old variables first
    ns = {**model, "__name__": "__main__", "text": text}
    out = Capture(limit)
    printed = Capture(limit, tee=out)
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = out
    try:
        error = execute(code, FILE, ns)
        if error is None:
            sys.stdout = sys.stderr = printed
            error = execute(output_code, OUTPUT_FILE, ns)
    finally:
        sys.stdout, sys.stderr = old
    result = None if error else parse("".join(printed.parts))
    if keep and not error:
        learner = ns
    return json.dumps({"out": "".join(out.parts), "cut": out.cut, "result": result, "error": error}, default=repr)

def call(expression, use_learner=False):
    """Evaluate an expression with the variables of the model, or of the learner's code."""
    try:
        return json.dumps({"value": eval(expression, dict(learner if use_learner else model))}, allow_nan=False)
    except Exception as e:
        return json.dumps({"error": "".join(traceback.format_exception_only(e)).rstrip()})
`;

  // Set by start(): evaluates an expression with the level's locked model.
  let callPython = () => Promise.reject(new Error("The level has not started yet"));
  const call = (expression) => callPython(expression, false);
  const callCode = (expression) => callPython(expression, true);

  function start({ dataUrl, dataBytes, dataName, storageKey, timeLimitMs = 10000, parsePy, checks, fixes = [], keepPassed = false, onPass, onChange, packages = [], files = {}, keepVariables = false }) {
    const WORKER_SRC = `
      import { loadPyodide } from ${JSON.stringify(PYODIDE_URL + "pyodide.mjs")};
      const ready = (async () => {
        const files = Promise.all(${JSON.stringify(Object.entries(files).map(([name, url]) => [name, new URL(url, location.href).href]))}.map(async ([name, url]) => {
          const r = await fetch(url);
          if (!r.ok) throw new Error("could not load " + name + " (HTTP " + r.status + ")");
          return [name, new Uint8Array(await r.arrayBuffer())];
        }));
        files.catch(() => {});   // reported below, once Python has loaded
        const py = await loadPyodide({ indexURL: ${JSON.stringify(PYODIDE_URL)} });
        ${packages.length ? `await py.loadPackage(${JSON.stringify(packages)});` : ""}
        for (const [name, bytes] of await files) py.FS.writeFile(name, bytes);
        py.runPython(${JSON.stringify(RUNNER_PY + "\n" + parsePy)});
        return py;
      })();
      ready.then(
        () => self.postMessage({ type: "ready" }),
        (err) => self.postMessage({ type: "failed", message: String(err && err.message || err) })
      );
      self.onmessage = async (e) => {
        const py = await ready;
        if (e.data.type === "debug") {
          try {
            if (e.data.setup) py.runPython(e.data.setup);
            self.postMessage({ type: "debug", reply: JSON.parse(py.globals.get("debug")(e.data.request)) });
          } catch (err) {
            self.postMessage({ type: "debug", failure: String(err && err.message || err) });
          }
          return;
        }
        if (e.data.type === "prepare") {
          py.globals.get("prepare")(e.data.modelCode, e.data.text);
          return;
        }
        if (e.data.type === "call") {
          self.postMessage({ type: "called", id: e.data.id, ...JSON.parse(py.globals.get("call")(e.data.expression, e.data.learner)) });
          return;
        }
        const reply = JSON.parse(py.globals.get("run")(e.data.code, e.data.outputCode, e.data.text, ${MAX_LINES}, ${keepVariables}));
        self.postMessage({ type: "done", ...reply });
      };
    `;
    const workerUrl = URL.createObjectURL(new Blob([WORKER_SRC], { type: "text/javascript" }));

    const $ = (id) => document.getElementById(id);
    const codeEl = $("code"), outEl = $("out"), runBtn = $("run"), statusEl = $("status");
    const starter = $("starter").textContent;
    const outputCode = $("output-code").textContent;
    $("locked").textContent = outputCode.trimEnd();
    const modelCode = $("model")?.textContent;
    if (modelCode) $("model-code").textContent = modelCode.trimEnd();
    let text = null, worker = null, pyReady = false, running = false, autoRan = false;
    let onDone = null, onDebug = null, debuggerReady = false;
    let lastCall = 0;
    const calls = new Map();   // id -> { resolve, reject }
    const passedChecks = new Map();   // check -> its answer, with keepPassed

    codeEl.value = localStorage.getItem(storageKey) || starter;
    codeEl.addEventListener("input", () => {
      allPassed = false;
      localStorage.setItem(storageKey, codeEl.value);
      fixBar.hidden = true;
      showChanges();
    });
    codeEl.addEventListener("keydown", (e) => {
      if (e.key === "Tab") {
        e.preventDefault();
        const { selectionStart: s, selectionEnd: t } = codeEl;
        codeEl.setRangeText("    ", s, t, "end");
        codeEl.dispatchEvent(new Event("input"));
      } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        run();
      }
    });

    $("reset").addEventListener("click", () => {
      if (!confirm("Replace your code with the original starter code?")) return;
      codeEl.value = starter;
      localStorage.removeItem(storageKey);
      passedChecks.clear();
      prepareModel();   // the learner's code may have changed its data
      fixBar.hidden = true;
      showChanges();
    });
    runBtn.addEventListener("click", run);

    // ---------- Changes and fixes ----------

    const make = (tag, className, text = "") => Object.assign(document.createElement(tag), { className, textContent: text });

    // A textarea can't color its text, so the highlights lie behind it.
    const editor = make("div", "editor"), behind = make("div", "behind"), sheet = make("div", "sheet");
    codeEl.before(editor);
    behind.append(sheet);
    editor.append(behind, codeEl);
    const fixBar = make("div", "fix-bar");
    fixBar.hidden = true;
    fixBar.setAttribute("role", "status");
    editor.before(fixBar);
    const changesEl = make("details", "changes");
    changesEl.open = true;
    editor.after(changesEl);

    const alignSheet = () => { sheet.style.transform = `translate(${-codeEl.scrollLeft}px, ${-codeEl.scrollTop}px)`; };
    codeEl.addEventListener("scroll", alignSheet);

    const getChanges = () => CodeDiff.compare(starter, codeEl.value);

    // Highlight every difference from the starter code and list old and new.
    function showChanges() {
      onChange?.();
      const changes = getChanges();
      sheet.innerHTML = changesEl.innerHTML = "";
      changesEl.hidden = !changes.length;
      const lines = codeEl.value.split("\n").map((text) => sheet.appendChild(make("div", "", text || " ")));
      changesEl.append(make("summary", "", `Changes from the starter code (${changes.length})`));
      for (const change of changes) {
        const block = make("div", "change");
        change.removed.forEach((text) => block.append(make("div", "old", "- " + text)));
        change.added.forEach((line, i) => {
          const shown = lines[change.line - 1 + i];
          shown.className = "new";
          shown.textContent = "";
          CodeDiff.mark(shown, line);
          if (!line.text) shown.textContent = " ";
          const row = make("div", "new", "+ ");
          CodeDiff.mark(row, line);
          block.append(row);
        });
        // Lines that were only removed leave a thin mark where they stood.
        if (!change.added.length) (lines[change.line - 1] || lines.at(-1)).classList.add("cut");
        changesEl.append(make("div", "where", `Line ${change.line}`), block);
      }
      alignSheet();
    }

    // Where a planted bug still is in the code, not counting comments.
    function findBug(code, { bad }) {
      let at = code.indexOf(bad);
      while (at >= 0 && code.slice(code.lastIndexOf("\n", at) + 1, at).includes("#")) at = code.indexOf(bad, at + 1);
      return at;
    }

    function setCode(code) {
      codeEl.value = code;
      localStorage.setItem(storageKey, code);
      showChanges();
    }

    // Fix the next planted bug, or all of them. Returns what was done:
    // { text, line, left }, with line = null if the code didn't change.
    function applyFixes(all) {
      const before = codeEl.value, done = [];
      let code = before;
      for (const fix of fixes) {
        const at = findBug(code, fix);
        if (at < 0) continue;
        code = code.slice(0, at) + fix.good + code.slice(at + fix.bad.length);
        done.push({ line: code.slice(0, at).split("\n").length, why: fix.why });
        if (!all) break;
      }
      if (!done.length) {
        const solution = fixes.reduce((s, f) => s.replace(f.bad, () => f.good), starter);
        if (allPassed || before.trimEnd() === solution.trimEnd()) return { text: "There are no bugs left to fix.", line: null, left: 0 };
        if (!confirm("None of the original bugs are left in your code. Replace all of it with a working solution?")) return null;
        code = solution;
        done.push({ line: 1, why: "Replaced the code with a working solution." });
      }
      setCode(code);
      return {
        text: done.map((d) => `Line ${d.line}: ${d.why}`).join("\n"),
        line: done[0].line,
        left: fixes.filter((f) => findBug(code, f) >= 0).length,
        undo: () => setCode(before),
      };
    }

    function fixHere(all) {
      if (running) return;
      const fix = applyFixes(all);
      if (!fix) return;
      fixBar.innerHTML = "";
      fixBar.hidden = false;
      fixBar.append(make("div", "why", fix.text));
      const add = (text, action) => {
        const b = make("button", "", text);
        b.addEventListener("click", action);
        fixBar.append(b);
      };
      if (fix.left) add(`Fix all the rest (${fix.left})`, () => fixHere(true));
      if (!fix.undo) return;
      add("Undo", () => { if (!running) { fix.undo(); fixBar.hidden = true; run(); } });
      const lineHeight = parseFloat(getComputedStyle(codeEl).lineHeight), y = (fix.line - 1) * lineHeight;
      if (y < codeEl.scrollTop || y > codeEl.scrollTop + codeEl.clientHeight - 3 * lineHeight) codeEl.scrollTop = y - codeEl.clientHeight / 3;
      run();
    }

    if (fixes.length) {
      const fixBtn = make("button", "", "🔧 Fix a bug");
      fixBtn.id = "fix";
      fixBtn.title = "Fix the next bug for me and show what changed";
      fixBtn.addEventListener("click", () => fixHere(false));
      $("reset").before(fixBtn);
    }

    // ---------- The locked model ----------

    function prepareModel() {
      if (modelCode && text && pyReady) worker.postMessage({ type: "prepare", modelCode, text });
    }

    callPython = async (expression, learner) => {
      while (!text || !pyReady) await new Promise((resolve) => setTimeout(resolve, 100));
      return new Promise((resolve, reject) => {
        calls.set(++lastCall, { resolve, reject });
        worker.postMessage({ type: "call", id: lastCall, expression, learner });
      });
    };

    function finishCall({ id, value, error }) {
      const waiting = calls.get(id);
      calls.delete(id);
      if (error) waiting.reject(new Error(error));
      else waiting.resolve(value);
    }

    function stopWorker() {
      worker.terminate();
      [...calls.keys()].forEach((id) => finishCall({ id, error: "Python was restarted. Please try again." }));
    }

    // Did the code pass every check when it last ran?
    let allPassed = false;

    function renderChecks(result) {
      const list = $("check-list");
      list.innerHTML = "";
      let passed = 0;
      checks.forEach((c, i) => {
        let state = "", got = "";
        if (result) {
          let ok = false;
          try { ok = c.pass(result); got = c.got(result); } catch (e) { got = "could not read"; }
          if (keepPassed && ok) passedChecks.set(c, got);
          if (passedChecks.has(c)) { ok = true; got = passedChecks.get(c); }
          state = ok ? "ok" : "bad";
          if (ok) passed++;
        }
        const el = document.createElement("div");
        el.className = "check " + state;
        el.innerHTML = `
          <div class="row"><span class="icon">${state === "ok" ? "✓" : state === "bad" ? "✗" : (i + 1)}</span><span class="q"></span></div>
          ${result ? `<div class="got">your answer: <span></span></div>` : ""}
          <details><summary>Hint</summary><div></div></details>`;
        el.querySelector(".q").textContent = c.q;
        if (result) el.querySelector(".got span").textContent = got;
        el.querySelector("details div").textContent = c.hint;
        list.appendChild(el);
      });
      $("score").textContent = `${passed} / ${checks.length} ${checks.length === 1 ? "check" : "checks"}`;
      $("bar").style.width = (100 * passed / checks.length) + "%";
      allPassed = passed === checks.length;
      $("win").classList.toggle("show", passed === checks.length);
    }

    function startWorker() {
      pyReady = debuggerReady = false;
      updateButton();
      worker = new Worker(workerUrl, { type: "module" });
      worker.onmessage = (e) => {
        if (e.data.type === "ready") {
          pyReady = true;
          updateButton();
          if (text) statusEl.textContent = "Ready";
          prepareModel();
          autoRun();
        } else if (e.data.type === "failed") {
          statusEl.textContent = "Could not start Python: " + e.data.message;
        } else if (e.data.type === "done") {
          onDone(e.data);
        } else if (e.data.type === "debug") {
          onDebug(e.data);
        } else if (e.data.type === "called") {
          finishCall(e.data);
        }
      };
      worker.onerror = (e) => {
        e.preventDefault();
        statusEl.textContent = "Could not start Python: " + (e.message || "the worker failed to load");
      };
    }

    // Run the code once on first load, so the checks show where things stand.
    function autoRun() {
      if (autoRan || !text || !pyReady) return;
      autoRan = true;
      run();
    }

    function updateButton() {
      runBtn.disabled = !(text && pyReady) || running;
      if (stepBtn) stepBtn.disabled = runBtn.disabled;
    }

    function run() {
      if (!text || !pyReady || running) return;
      running = true;
      updateButton();
      statusEl.textContent = "Running…";
      outEl.textContent = "";
      const started = performance.now();
      const timer = setTimeout(() => {
        stopWorker();
        running = false;
        outEl.innerHTML = `<span class="err"></span>`;
        outEl.firstChild.textContent = `Stopped: the code ran longer than ${timeLimitMs / 1000} seconds. Is there an endless loop?`;
        renderChecks(null);
        onChange?.();
        statusEl.textContent = "Restarting Python…";
        startWorker();
      }, timeLimitMs);
      onDone = ({ out, cut, result, error }) => {
        clearTimeout(timer);
        running = false;
        updateButton();
        statusEl.textContent = `Finished in ${Math.round(performance.now() - started)} ms`;
        outEl.textContent = out + (cut ? `\n… output cut at ${MAX_LINES} lines` : "");
        if (error) {
          const span = document.createElement("span");
          span.className = "err";
          span.textContent = (out && !out.endsWith("\n") ? "\n" : "") + error;
          outEl.appendChild(span);
        }
        renderChecks(result);
        if (allPassed) onPass?.();
      };
      worker.postMessage({ type: "run", code: codeEl.value, outputCode, text });
    }

    // Sends one request to debugger.py and waits for its reply. Each reply
    // should come quickly; one statement that takes too long is stopped.
    async function debugRequest(request) {
      let setup = null;
      if (!debuggerReady) {
        const r = await fetch(DEBUGGER_PY_URL, { cache: "no-cache" });
        if (!r.ok) throw new Error("Could not load the debugger: HTTP " + r.status);
        setup = await r.text();
      }
      while (!pyReady) await new Promise((resolve) => setTimeout(resolve, 100));
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          stopWorker();
          onChange?.();
          startWorker();
          reject(new Error(`Stopped: one statement ran longer than ${2 * timeLimitMs / 1000} seconds. Press Restart to begin again.`));
        }, 2 * timeLimitMs);
        onDebug = ({ reply, failure }) => {
          clearTimeout(timer);
          if (failure) return reject(new Error(failure));
          debuggerReady = true;
          resolve(reply);
        };
        worker.postMessage({ type: "debug", setup, request: JSON.stringify(request) });
      });
    }

    let stepBtn = null;
    if (window.Debugger) {
      const debug = Debugger.create({
        request: debugRequest,
        program: () => ({ code: codeEl.value, output_code: outputCode, text, limit: MAX_LINES }),
        changes: getChanges,
        fix: fixes.length ? () => applyFixes(false) : null,
        onClose: (edited) => {
          stepBtn.focus();
          if (edited) { fixBar.hidden = true; run(); }
        },
      });
      stepBtn = document.createElement("button");
      stepBtn.id = "step-through";
      stepBtn.textContent = "🔍 Step through";
      stepBtn.title = "Run your code one step at a time and see the data in every variable";
      stepBtn.addEventListener("click", debug.open);
      runBtn.after(stepBtn);
    }

    // Stream the dataset so the status line can show how much has arrived.
    // Servers may send it gzipped, so count the bytes after decompression
    // against the file's known size.
    async function loadText() {
      const r = await fetch(dataUrl);
      if (!r.ok) throw new Error("HTTP " + r.status);
      if (!r.body || !dataBytes) return r.text();
      const reader = r.body.getReader(), decoder = new TextDecoder();
      const parts = [];
      let received = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        received += value.length;
        parts.push(decoder.decode(value, { stream: true }));
        const pct = Math.min(100, Math.round(100 * received / dataBytes));
        statusEl.textContent = `Loading ${dataName}… ${pct}%` + (pyReady ? "" : " (and Python)");
      }
      parts.push(decoder.decode());
      return parts.join("");
    }

    showChanges();
    renderChecks(null);
    startWorker();
    loadText()
      .then((t) => {
        text = t;
        prepareModel();
        updateButton();
        statusEl.textContent = pyReady ? "Ready" : "Loading Python…";
        autoRun();
      })
      .catch((e) => { statusEl.textContent = "Could not load the dataset: " + e.message; });
  }

  // The goal animation frame: a caption, a Replay button, and a sleep() that
  // stops the old run when Replay starts a new one. With reduced motion, every
  // sleep is instant and the animation shows its last frame.
  function demo(play) {
    const captionEl = document.getElementById("demo-caption");
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let runId = 0;
    const startRun = () => {
      const id = ++runId;
      const alive = () => id === runId;
      const sleep = (ms) => new Promise((resolve, reject) =>
        setTimeout(() => alive() ? resolve() : reject("cancelled"), reduced ? 0 : ms));
      const caption = (t) => { captionEl.textContent = t; };
      play({ sleep, caption, alive, reduced }).catch(() => {});
    };
    document.getElementById("demo-replay").addEventListener("click", startRun);
    startRun();
  }

  return { start, demo, repr, call, callCode };
})();
