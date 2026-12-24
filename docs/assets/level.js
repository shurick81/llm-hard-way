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
//   });
//
//   Level.demo(async ({ sleep, caption, alive, reduced }) => { ... });
//
// Python runs in a Web Worker with Pyodide (CPython compiled to WebAssembly).
// The worker loads Python once and is reused for every run. If the code runs
// too long, the page kills the worker and starts a fresh one.
window.Level = (() => {
  const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
  const MAX_LINES = 2000;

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

def run(code, output_code, text, limit):
    ns = {"__name__": "__main__", "text": text}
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
    return json.dumps({"out": "".join(out.parts), "cut": out.cut, "result": result, "error": error}, default=repr)
`;

  function start({ dataUrl, dataBytes, dataName, storageKey, timeLimitMs = 10000, parsePy, checks }) {
    const WORKER_SRC = `
      import { loadPyodide } from ${JSON.stringify(PYODIDE_URL + "pyodide.mjs")};
      const ready = (async () => {
        const py = await loadPyodide({ indexURL: ${JSON.stringify(PYODIDE_URL)} });
        py.runPython(${JSON.stringify(RUNNER_PY + "\n" + parsePy)});
        return py.globals.get("run");
      })();
      ready.then(
        () => self.postMessage({ type: "ready" }),
        (err) => self.postMessage({ type: "failed", message: String(err && err.message || err) })
      );
      self.onmessage = async (e) => {
        const run = await ready;
        const reply = JSON.parse(run(e.data.code, e.data.outputCode, e.data.text, ${MAX_LINES}));
        self.postMessage({ type: "done", ...reply });
      };
    `;
    const workerUrl = URL.createObjectURL(new Blob([WORKER_SRC], { type: "text/javascript" }));

    const $ = (id) => document.getElementById(id);
    const codeEl = $("code"), outEl = $("out"), runBtn = $("run"), statusEl = $("status");
    const starter = $("starter").textContent;
    const outputCode = $("output-code").textContent;
    $("locked").textContent = outputCode.trimEnd();
    let text = null, worker = null, pyReady = false, running = false, autoRan = false;

    codeEl.value = localStorage.getItem(storageKey) || starter;
    codeEl.addEventListener("input", () => localStorage.setItem(storageKey, codeEl.value));
    codeEl.addEventListener("keydown", (e) => {
      if (e.key === "Tab") {
        e.preventDefault();
        const { selectionStart: s, selectionEnd: t } = codeEl;
        codeEl.setRangeText("    ", s, t, "end");
        localStorage.setItem(storageKey, codeEl.value);
      } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        run();
      }
    });

    $("reset").addEventListener("click", () => {
      if (!confirm("Replace your code with the original starter code?")) return;
      codeEl.value = starter;
      localStorage.removeItem(storageKey);
    });
    runBtn.addEventListener("click", run);

    function renderChecks(result) {
      const list = $("check-list");
      list.innerHTML = "";
      let passed = 0;
      checks.forEach((c, i) => {
        let state = "", got = "";
        if (result) {
          let ok = false;
          try { ok = c.pass(result); got = c.got(result); } catch (e) { got = "could not read"; }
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
      $("score").textContent = `${passed} / ${checks.length} checks`;
      $("bar").style.width = (100 * passed / checks.length) + "%";
      $("win").classList.toggle("show", passed === checks.length);
    }

    function startWorker() {
      pyReady = false;
      updateButton();
      worker = new Worker(workerUrl, { type: "module" });
      worker.onmessage = (e) => {
        if (e.data.type === "ready") {
          pyReady = true;
          updateButton();
          if (text) statusEl.textContent = "Ready";
          autoRun();
        } else if (e.data.type === "failed") {
          statusEl.textContent = "Could not start Python: " + e.data.message;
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
    }

    function run() {
      if (!text || !pyReady || running) return;
      running = true;
      updateButton();
      statusEl.textContent = "Running…";
      outEl.textContent = "";
      const started = performance.now();
      const timer = setTimeout(() => {
        worker.terminate();
        running = false;
        outEl.innerHTML = `<span class="err"></span>`;
        outEl.firstChild.textContent = `Stopped: the code ran longer than ${timeLimitMs / 1000} seconds. Is there an endless loop?`;
        renderChecks(null);
        statusEl.textContent = "Restarting Python…";
        startWorker();
      }, timeLimitMs);
      worker.onmessage = (e) => {
        if (e.data.type !== "done") return;
        clearTimeout(timer);
        running = false;
        updateButton();
        statusEl.textContent = `Finished in ${Math.round(performance.now() - started)} ms`;
        const { out, cut, result, error } = e.data;
        outEl.textContent = out + (cut ? `\n… output cut at ${MAX_LINES} lines` : "");
        if (error) {
          const span = document.createElement("span");
          span.className = "err";
          span.textContent = (out && !out.endsWith("\n") ? "\n" : "") + error;
          outEl.appendChild(span);
        }
        renderChecks(result);
      };
      worker.postMessage({ code: codeEl.value, outputCode, text });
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

    renderChecks(null);
    startWorker();
    loadText()
      .then((t) => {
        text = t;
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

  return { start, demo, repr };
})();
