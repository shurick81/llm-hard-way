# The step-by-step mode of the gamified levels (the page side is debugger.js).
#
# The learner's code can't simply be paused inside a Web Worker, so it is
# rewritten into a generator that yields an event number before every
# statement and after every loop iteration. Between two events the program
# stands still and all its variables can be read in full. Going back means
# running again from the start and stopping earlier.
#
# level.js loads this file into the namespace of its own Python code, which
# provides Capture, FILE, OUTPUT_FILE and model.
import ast, bisect, collections, copy, itertools, json, linecache, random, re, symtable, sys, time, traceback, types

SLICE_SECONDS = 0.15   # how long to run before reporting back to the page
TEXT_ROW = 88          # characters per row when showing a long string
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


# ---------- Rewriting the code ----------

def _parse(source):
    return ast.parse(source).body

def _is_simple(node):
    """True if evaluating the expression again can't change anything."""
    allowed = (ast.Name, ast.Constant, ast.Tuple, ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp,
               ast.expr_context, ast.cmpop, ast.boolop, ast.operator, ast.unaryop)
    return all(isinstance(n, allowed) for n in ast.walk(node))

def _names(target):
    return [n.id for n in ast.walk(target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]

def _touches(stmt):
    """Which variables a statement changes: (name, where, key expression)."""
    found = []

    def target(node):
        if isinstance(node, (ast.Tuple, ast.List)):
            for item in node.elts:
                target(item)
        elif isinstance(node, ast.Starred):
            target(node.value)
        elif isinstance(node, ast.Name):
            found.append((node.id, "all", None))
        elif isinstance(node, ast.Subscript):
            key, inner = node.slice, node.value
            # d[a][b] = x and d.setdefault(a, {})[b] = x both change d[a].
            while not isinstance(inner, ast.Name):
                if isinstance(inner, ast.Subscript):
                    key, inner = inner.slice, inner.value
                elif isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) and inner.args:
                    key, inner = inner.args[0], inner.func.value
                else:
                    return
            found.append((inner.id, "key", key) if _is_simple(key) else (inner.id, "all", None))

    if isinstance(stmt, ast.Assign):
        for t in stmt.targets:
            target(t)
    elif isinstance(stmt, (ast.AugAssign, ast.AnnAssign)):
        target(stmt.target)
    elif isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
        found.append((stmt.name, "all", None))
    elif isinstance(stmt, ast.With):
        for item in stmt.items:
            if item.optional_vars:
                target(item.optional_vars)
    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            name, method = call.func.value.id, call.func.attr
            if method in ("append", "extend"):
                found.append((name, "end", None))
            elif method in ("add", "setdefault") and call.args and _is_simple(call.args[0]):
                found.append((name, "key", call.args[0]))
            elif method in ("add", "setdefault", "insert", "update", "sort", "reverse", "pop", "remove", "discard", "clear"):
                found.append((name, "all", None))
    return found


class _StepInto(ast.NodeTransformer):
    """Turns calls of the learner's own functions into calls that can pause."""
    def __init__(self, functions):
        self.functions = functions

    def _skip(self, node):
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = _skip
    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _skip

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in self.functions:
            call = ast.Call(ast.Name("__call", ast.Load()), [node.func, *node.args], node.keywords)
            return ast.copy_location(ast.YieldFrom(ast.copy_location(call, node)), node)
        return node


class _Program:
    """The rewritten code, plus tables that describe its events and loops."""
    def __init__(self, sources):
        self.events = [None]
        self.loops = []
        trees = []
        for filename, source in sources:
            compile(source, filename, "exec")   # report syntax errors in the original code
            trees.append(ast.parse(source))
        self.functions = {n.name for tree in trees for n in ast.walk(tree) if self._can_step_into(n)}
        self.codes = [self._rewrite(i, filename, source, tree)
                      for i, ((filename, source), tree) in enumerate(zip(sources, trees))]

    @staticmethod
    def _can_step_into(node):
        return (isinstance(node, ast.FunctionDef) and not node.decorator_list
                and not any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)) for n in ast.walk(node)))

    def _rewrite(self, file, filename, source, tree):
        self.file = file
        symbols = symtable.symtable(source, filename, "exec").get_symbols()
        shared = [s.get_name() for s in symbols if s.is_assigned() or s.is_imported() or s.is_namespace()]
        future = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        steps = _StepInto(self.functions)
        body = [steps.visit(n) for n in tree.body if n not in future]
        program = _parse("def __program():\n    yield 0")[0]
        program.body = ([ast.Global(shared)] if shared else []) + self._block(body, None, ()) + _parse("if False: yield 0")
        module = ast.Module(future + [program], [])
        return compile(ast.fix_missing_locations(module), filename, "exec")

    def _event(self, node, scope, loops, touches=(), **extra):
        number = len(self.events)
        self.events.append({"file": self.file, "scope": scope, "line": node.lineno, "loops": loops, "touches": touches,
                            "pre": None, "end": None, "test": None, **extra})
        return number

    @staticmethod
    def _yield(number, node):
        return ast.copy_location(ast.Expr(ast.Yield(ast.Constant(number))), node)

    def _block(self, stmts, scope, loops):
        out = []
        for s in stmts:
            out += self._stmt(s, scope, loops)
        return out

    def _nested(self, s, scope, loops):
        for field in ("body", "orelse", "finalbody"):
            if getattr(s, field, None):
                setattr(s, field, self._block(getattr(s, field), scope, loops))
        for part in getattr(s, "handlers", None) or getattr(s, "cases", None) or []:
            part.body = self._block(part.body, scope, loops)

    def _stmt(self, s, scope, loops):
        if isinstance(s, (ast.Global, ast.Nonlocal)) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
            return [s]
        if isinstance(s, (ast.For, ast.While)):
            return self._loop(s, scope, loops)

        touches = _touches(s)
        number = self._event(s, scope, loops, touches=touches)
        out = [self._yield(number, s)]
        if isinstance(s, ast.Continue):
            return out + [self._yield(self.loops[loops[-1]]["end"], s), s]
        if isinstance(s, ast.If) and _is_simple(s.test):
            self.events[number]["test"] = compile(ast.Expression(copy.deepcopy(s.test)), "<test>", "eval")

        if scope is None:
            # The code now lives in a function, where these two aren't allowed.
            if isinstance(s, ast.ImportFrom) and s.names[0].name == "*":
                return out + _parse(f"exec({ast.unparse(s)!r}, globals())")
            if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
                s = ast.copy_location(ast.Assign([s.target], s.value) if s.value else ast.Pass(), s)
        if isinstance(s, DEFINITIONS):
            out.append(s)
            if scope is None and self._can_step_into(s):
                out += self._stepping_copy(s)
            return out

        self._nested(s, scope, loops)
        out.append(s)
        # Remember which key was changed, while its variables still hold it.
        for k, (_, where, key) in enumerate(touches):
            if where == "key":
                out.append(ast.copy_location(
                    ast.Assign([ast.Name(f"__k_{number}_{k}", ast.Store())], copy.deepcopy(key)), s))
        return out

    def _loop(self, s, scope, loops):
        lid = len(self.loops)
        inside = loops + (lid,)
        is_for = isinstance(s, ast.For)
        targets = [(n, "all", None) for n in _names(s.target)] if is_for else []
        loop = {
            "file": self.file, "scope": scope, "line": s.lineno, "first": s.body[0].lineno, "last": s.body[-1].end_lineno,
            "kind": "for" if is_for else "while", "names": [t[0] for t in targets],
            "source": ast.unparse(s.iter if is_for else s.test),
        }
        self.loops.append(loop)
        loop["pre"] = self._event(s, scope, loops, touches=targets, pre=lid)
        loop["end"] = self._event(s, scope, inside, touches=targets, end=lid)
        body = self._block(s.body, scope, inside) + [self._yield(loop["end"], s)]
        s.orelse = self._block(s.orelse, scope, loops)
        # Loop starts are negative, so the runner can note them cheaply.
        out = [self._yield(-loop["pre"], s)]
        index = f"__i_{lid}"
        if is_for:
            # for x in items  ->  for index, x in enumerate(items)
            items = ast.NamedExpr(ast.Name(f"__s_{lid}", ast.Store()), s.iter)
            s.iter = ast.copy_location(ast.Call(ast.Name("__enumerate", ast.Load()), [ast.copy_location(items, s.iter)], []), s.iter)
            s.target = ast.copy_location(ast.Tuple([ast.Name(index, ast.Store()), s.target], ast.Store()), s.target)
        else:
            out += _parse(f"{index} = -1")
            body = _parse(f"{index} += 1") + body
        s.body = body
        return out + [s]

    def _stepping_copy(self, s):
        """A second version of a function that pauses like the main code."""
        twin = copy.deepcopy(s)
        twin.name = "__gen_" + s.name
        # Default values are taken from the original, so they exist only once.
        twin.args.defaults = [ast.Constant(None) for _ in twin.args.defaults]
        twin.args.kw_defaults = [d and ast.Constant(None) for d in twin.args.kw_defaults]
        steps = _StepInto(self.functions)
        twin.body = self._block([steps.visit(n) for n in twin.body], s.name, ()) + _parse("if False: yield 0")
        return [twin] + _parse(f"__link({s.name}, {twin.name})")


def _link(function, twin):
    twin.__defaults__, twin.__kwdefaults__ = function.__defaults__, function.__kwdefaults__
    function.__steps__ = twin

def _call(function, /, *args, **kwargs):
    twin = getattr(function, "__steps__", None)
    if twin is None:
        return function(*args, **kwargs)
    return (yield from twin(*args, **kwargs))


# ---------- Showing values ----------

SEQUENCES = (list, tuple, range, collections.deque)
MAPPINGS = (dict,)
SETS = (set, frozenset, type({}.keys()), type({}.values()), type({}.items()))
CONTAINERS = SEQUENCES + MAPPINGS + SETS

def _short(v, room=60):
    """repr(v), cut with … when it doesn't fit. Never reads a whole big value."""
    if isinstance(v, str):
        r = repr(v[:room + 1])
        return r if len(v) <= room and len(r) <= room + 2 else r[:room] + "…"
    if type(v) in (list, tuple, set, frozenset, dict) and v:
        is_dict = type(v) is dict
        left, right = {"list": "[]", "tuple": "()"}.get(type(v).__name__, "{}")
        parts, used = [], 0
        for item in v.items() if is_dict else v:
            if used >= room:
                parts.append("…")
                break
            fit = max(12, room - used)
            part = f"{_short(item[0], fit)}: {_short(item[1], fit)}" if is_dict else _short(item, fit)
            parts.append(part)
            used += len(part) + 2
        if len(v) == 1 and type(v) is tuple:
            right = ",)"
        return left + ", ".join(parts) + right
    if isinstance(v, types.FunctionType):
        args = v.__code__.co_varnames[:v.__code__.co_argcount]
        return f"function {v.__name__}({', '.join(args)})"
    if type(v).__name__ == "ndarray" and v.ndim > 1 and room <= 100:
        return "array of " + " × ".join(f"{n:,}" for n in v.shape)
    if isinstance(v, CONTAINERS) and len(v) > room:
        return f"{type(v).__name__} with {len(v):,} items…"
    try:
        r = repr(v)
    except Exception:
        r = f"<{type(v).__name__}>"
    return r if len(r) <= room + 2 else r[:room] + "…"

def _cell(v, room=60):
    text = _short(v, room)
    return {"t": text, "open": "…" in text and isinstance(v, (str, *CONTAINERS)) or isinstance(v, (list, set, dict)) and len(v) > 0}

def _length(v):
    return len(v) if isinstance(v, (str, *CONTAINERS)) else None

def _items(v, start, stop):
    if isinstance(v, (str, list, tuple, range)):
        return v[start:stop]
    return itertools.islice(v.items() if isinstance(v, MAPPINGS) else v, start, stop)

def _position(v, key):
    """Where a key stands in a container."""
    try:
        if isinstance(v, MAPPINGS + SETS):
            return next((i for i, k in enumerate(v) if k is key or k == key), None)
        if isinstance(key, int):
            return key + len(v) if key < 0 else key
    except Exception:
        pass
    return None


# ---------- Running and pausing ----------

class Session:
    def __init__(self, code, output_code, text, limit):
        self.sources = [(FILE, code), (OUTPUT_FILE, output_code)]
        self.text, self.limit = text, limit
        self.random_state = random.getstate()
        self.rows = []
        self.program = self.syntax_error = None
        try:
            self.program = _Program(self.sources)
        except SyntaxError as e:
            self.syntax_error = e
        for filename, source in self.sources:
            linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        self.restart()

    def restart(self):
        random.setstate(self.random_state)
        self.ns = {**model, "__name__": "__main__", "text": self.text,
                   "__enumerate": enumerate, "__call": _call, "__link": _link}
        self.out = Capture(self.limit)
        self.count, self.event, self.starts = 0, None, {}
        self.executed = collections.deque(maxlen=64)
        self.finished, self.error, self.error_frames = False, None, None
        self.plan = []
        if self.syntax_error:
            self.finished = True
            self.error = "".join(traceback.format_exception_only(self.syntax_error)).rstrip()
            self.generator = None
        else:
            self.generator = self._main()
            self.plan = [{"count": 1}]   # stop before the first statement

    def _main(self):
        for code in self.program.codes:
            exec(code, self.ns)
            yield from self.ns.pop("__program")()

    def _live_frames(self):
        frames, g = [], self.generator
        while isinstance(g, types.GeneratorType):
            f = g.gi_frame
            if f is not None and f.f_code.co_filename in (FILE, OUTPUT_FILE):
                frames.append(f)
            g = g.gi_yieldfrom
        return frames

    # A plan is a list of stages. A stage ends after `count` events, or at an
    # event in `stops` for which check(event) is true.
    def run_slice(self):
        deadline = time.perf_counter() + SLICE_SECONDS
        saved = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = self.out
        try:
            while self.plan and not self.finished:
                stage = self.plan[0]
                if stage.get("restart"):
                    rest = self.plan[1:]
                    self.restart()
                    self.plan = rest
                    continue
                if self._run_stage(stage):
                    self.plan.pop(0)
                elif time.perf_counter() > deadline:
                    return False
            self.plan = []
            return True
        except BaseException as e:
            self._fail(e)
            return True
        finally:
            sys.stdout, sys.stderr = saved

    def _run_stage(self, stage):
        chunk, left = 4096, stage.get("count")
        if left is not None:
            chunk = min(chunk, left)
            if chunk <= 0:
                return True
        stops, check = stage.get("stops", ()), stage.get("check")
        starts, ran = self.starts, self.executed.append
        count = before = self.count
        event = self.event
        try:
            for event in itertools.islice(self.generator, chunk):
                count += 1
                if event < 0:
                    event = -event
                    starts[event] = count
                ran(event)
                if event in stops and (check is None or check(event)):
                    return True
        finally:
            self.count, self.event = count, event
        if count - before < chunk:
            self.finished, self.event = True, None
            return True
        if left is not None:
            stage["count"] = left - chunk
            return stage["count"] == 0
        return False

    def _fail(self, e):
        tb = traceback.TracebackException.from_exception(e)
        tb.stack = traceback.StackSummary.from_list([f for f in tb.stack if f.filename in (FILE, OUTPUT_FILE)])
        self.error = "".join(tb.format()).rstrip().replace("__program", "<module>").replace("__gen_", "")
        frames, t = [], e.__traceback__
        while t:
            if t.tb_frame.f_code.co_filename in (FILE, OUTPUT_FILE) and t.tb_frame.f_code.co_name.startswith(("__program", "__gen_")):
                frames.append((t.tb_frame, t.tb_lineno))
            t = t.tb_next
        self.error_frames, self.finished, self.plan = frames, True, []

    # ---------- Commands ----------

    def command(self, name, **args):
        if self.program:
            self.executed.clear()
            if self.event:
                self.executed.append(self.event)
            self.rewound = False
            getattr(self, "do_" + name)(**args)

    def do_step(self):
        self.plan = [{"count": 1}]

    def do_over(self, depth):
        self.plan = [self._until_depth(depth)]

    def do_out(self, depth):
        self.plan = [self._until_depth(depth - 1)]

    def do_end(self):
        self.plan = [{}]

    def do_goto(self, count):
        self.rewound = True
        self.plan = [{"restart": True}, {"count": count}]

    def do_line(self, file, line):
        events = self.program.events
        lines = [e["line"] for e in events if e and e["file"] == file and e["line"] >= line]
        if not lines:
            return
        line = min(lines)   # a blank line or a comment means the next statement
        stops = {i for i, e in enumerate(events) if e and e["file"] == file and e["line"] == line}
        here, there = self.event and events[self.event], events[min(stops)]
        passed = here is None or (
            here["scope"] is None and there["scope"] is None
            and (file, line) <= (here["file"], here["line"]) and not set(here["loops"]) & set(there["loops"])
            and events[self.event]["end"] is None)
        self.rewound = passed
        self.plan = ([{"restart": True}] if passed else []) + [{"stops": stops}]

    def do_iterate(self, loop, depth, times):
        self.plan = [self._iterations(loop, depth, times)]

    def do_seek(self, loop, depth, done):
        """Go to the moment when `done` iterations of the loop are finished."""
        now = next((l["done"] for l in self._loops(depth - 1) if l["id"] == loop), 0)
        if done > now:
            self.plan = [self._iterations(loop, depth, done - now)]
        else:
            self.rewound = True
            self.plan = [{"restart": True}, {"count": self.starts[self.program.loops[loop]["pre"]]}]
            if done:
                self.plan.append(self._iterations(loop, depth, done))

    def _until_depth(self, depth):
        if depth <= 1:
            return {"stops": {i for i, e in enumerate(self.program.events) if e and e["scope"] is None}}
        return {"stops": set(range(1, len(self.program.events))), "check": lambda _: len(self._live_frames()) <= depth}

    def _iterations(self, lid, depth, times):
        """Stop after some iterations, or when the loop is over (times=None)."""
        end, in_main = self.program.loops[lid]["end"], self.program.loops[lid]["scope"] is None
        stops = {i for i, e in enumerate(self.program.events)
                 if e and lid not in e["loops"] and (e["scope"] is None or not in_main)}
        if times is not None:
            stops.add(end)
        left = times

        def check(event):
            nonlocal left
            if event != end:
                return in_main or len(self._live_frames()) <= depth
            if not in_main and len(self._live_frames()) != depth:
                return False
            left -= 1
            return left <= 0
        return {"stops": stops, "check": check}

    # ---------- What the page shows ----------

    def _collect_frames(self):
        if self.error_frames:
            frames = self.error_frames
        elif self.generator:
            frames = [(f, f.f_lineno) for f in self._live_frames()]
        else:
            frames = []
        result = [{"name": None, "raw": None, "line": None, "file": None, "values": self.ns}]
        for f, line in frames:
            item = {"raw": f.f_locals, "line": line, "file": 0 if f.f_code.co_filename == FILE else 1}
            if f.f_code.co_name == "__program":
                result[0].update(item)
            else:
                result.append({"name": f.f_code.co_name.removeprefix("__gen_"), "values": f.f_locals, **item})
        self.frames = result

    def _visible(self, frame):
        return {k: v for k, v in frame["values"].items() if not k.startswith("__") and not isinstance(v, types.ModuleType)}

    def _loops(self, depth):
        """The loops that the frame at this depth is inside of, outermost first."""
        frame, table = self.frames[depth], self.program.loops
        event = self.program.events[self.event] if self.event else None
        if frame["raw"] is None or self.finished and not self.error:
            return []
        if event and depth == len(self.frames) - 1 and not self.error:
            ids = event["loops"] + ((event["pre"],) if event["pre"] is not None else ())
        else:
            ids = [i for i, l in enumerate(table) if (l["file"], l["scope"]) == (frame["file"], frame["name"])
                   and l["first"] <= frame["line"] <= l["last"]]
            event = None
        result = []
        for lid in ids:
            loop, raw = table[lid], frame["raw"]
            info = {"id": lid, "depth": depth + 1, "line": loop["line"], "file": loop["file"], "first": loop["first"], "last": loop["last"],
                    "kind": loop["kind"], "source": loop["source"], "names": ", ".join(loop["names"]),
                    "started": False, "done": 0, "total": None, "items": [], "start": 0, "index": 0}
            result.append(info)
            index = raw.get(f"__i_{lid}")
            if event and event["pre"] == lid or index is None:
                continue
            info.update(started=True, index=index, start=index, done=index + (1 if event and event["end"] == lid else 0))
            values = {n: frame["values"][n] for n in loop["names"] if n in frame["values"]}
            info["values"] = [{"name": n, "t": _short(v, 40)} for n, v in values.items()]
            items = raw.get(f"__s_{lid}")
            info["total"] = _length(items)
            if info["total"] is not None:
                info["start"] = start = max(0, index - 6)
                keys = iter(items) if isinstance(items, MAPPINGS) else None
                window = itertools.islice(keys, start, index + 24) if keys else _items(items, start, index + 24)
                info["items"] = [_short(v, 30) for v in window]
            elif values:
                info["items"] = [", ".join(_short(v, 30) for v in values.values())]
        return result

    def _changes(self):
        """What the statements since the last pause have changed."""
        ran = list(self.executed)
        if not self.finished:
            ran = ran[:-1]
        if self.rewound:
            ran = ran[-1:]
        inside = self.program.events[self.event]["loops"] if self.event else ()
        at_end = self.program.events[self.event]["end"] if self.event else None
        found = {}
        for number in ran:
            e = self.program.events[number]
            loop = e["pre"] if e["pre"] is not None else e["end"]
            if loop is not None and loop not in inside:
                continue   # the loop has ended, so its variables didn't change
            depth = next((i for i in reversed(range(len(self.frames))) if self.frames[i]["name"] == e["scope"]), None)
            if depth is None:
                continue
            frame = self.frames[depth]
            for k, (name, where, _) in enumerate(e["touches"]):
                if name not in frame["values"]:
                    if name not in self.ns:
                        continue
                    depth, value = 0, self.ns[name]
                else:
                    value = frame["values"][name]
                position = None
                if where == "end" and _length(value):
                    position = len(value) - 1
                elif where == "key" and frame["raw"] is not None:
                    key = f"__k_{number}_{k}"
                    if key in frame["raw"]:
                        position = _position(value, frame["raw"][key])
                found.pop((depth, name), None)
                found[depth, name] = position
        return [{"frame": d, "name": n, "position": p} for (d, n), p in found.items()]

    def state(self):
        self._collect_frames()
        event = self.program.events[self.event] if self.program and self.event else None
        result = {
            "count": self.count, "finished": self.finished, "error": self.error, "out": "".join(self.out.parts), "cut": self.out.cut,
            "file": event["file"] if event else None, "line": event["line"] if event else None,
            "changes": self._changes() if self.program else [], "notes": [],
            "frames": [],
        }
        if self.error and self.error_frames:
            top = self.frames[-1]
            result.update(file=top["file"], line=top["line"])
        elif self.syntax_error:
            files = [f for f, _ in self.sources]
            result.update(file=files.index(self.syntax_error.filename) if self.syntax_error.filename in files else 0,
                          line=self.syntax_error.lineno)
        for depth, frame in enumerate(self.frames):
            result["frames"].append({
                "name": frame["name"], "file": frame["file"], "line": frame["line"],
                "loops": self._loops(depth) if self.program else [],
                "vars": [{"name": k, "type": type(v).__name__, "len": _length(v), "t": _short(v, 70)}
                         for k, v in self._visible(frame).items()],
            })
        if event and event["test"] and not self.error:
            try:
                answer = bool(eval(event["test"], self.ns, dict(self.frames[-1]["values"])))
                result["notes"].append({"file": event["file"], "line": event["line"], "t": f"→ {answer}"})
            except Exception:
                pass
        return result

    # ---------- Looking inside a variable ----------

    def _resolve(self, frame, name, path):
        """Follow a path of positions into a variable: (value, labels)."""
        value, labels = self._visible(self.frames[frame])[name], []
        for i in path:
            item = next(iter(_items(value, i, i + 1)))
            if isinstance(value, MAPPINGS):
                labels.append("[" + _short(item[0], 24) + "]")
                item = item[1]
            else:
                labels.append(f"[{i}]")
            value = item
        return value, labels

    def _text_rows(self, s):
        for known, starts in self.rows:
            if known is s:
                return starts
        starts = [m.start() for m in re.finditer(r"[^\n]{1,%d}\n?|\n" % TEXT_ROW, s)]
        self.rows = [(s, starts)] + self.rows[:2]
        return starts

    def view(self, frame, name, path, start, rows, width):
        try:
            value, labels = self._resolve(frame, name, path)
        except (KeyError, IndexError, StopIteration):
            return {"gone": True}
        result = {"type": type(value).__name__, "len": _length(value), "labels": labels, "perRow": 1, "start": start}
        if isinstance(value, str):
            starts = self._text_rows(value)
            stop = min(start + rows, len(starts))
            ends = starts[start + 1:stop + 1] + [len(value)]
            result.update(kind="text", rows=len(starts), lines=[[a, value[a:b]] for a, b in zip(starts[start:stop], ends)])
        elif isinstance(value, MAPPINGS):
            result.update(kind="map", rows=len(value),
                          cells=[[_cell(k, 40), _cell(v, max(20, width - 50))] for k, v in _items(value, start, start + rows)])
        elif isinstance(value, CONTAINERS):
            widest = max((len(_short(v, 60)) for v in _items(value, 0, 200)), default=1)
            per_row = next((n for n in (20, 10, 5, 4, 2) if n * (widest + 3) <= width), 1)
            room = 60 if per_row > 1 else max(60, width - 4)
            result.update(kind="list", perRow=per_row, rows=-(-len(value) // per_row),
                          cells=[_cell(v, room) for v in _items(value, start * per_row, (start + rows) * per_row)])
        else:
            result.update(kind="value", rows=1, text=_short(value, 20000))
        return result

    def row_of(self, frame, name, path, position, **_):
        """The text row that holds a character."""
        value, _ = self._resolve(frame, name, path)
        return bisect.bisect_right(self._text_rows(value), position) - 1

    def find(self, frame, name, path, query, start):
        """The position of the next match, going around at the end."""
        value, _ = self._resolve(frame, name, path)
        if isinstance(value, str):
            at = value.find(query, start)
            return at if at >= 0 else value.find(query)
        if not isinstance(value, CONTAINERS):
            return -1
        def search(first, last):
            keys = itertools.islice(value, first, last)
            return next((i for i, v in enumerate(keys, first) if query in repr(v)), -1)
        at = search(start, None)
        return at if at >= 0 else search(0, start)


_session = None

def debug(request):
    """The page sends a JSON request and gets a JSON reply."""
    global _session
    r = json.loads(request) if isinstance(request, str) else request
    action, args = r["action"], r.get("args", {})
    if action == "start":
        _session = None   # free the old variables first
        _session = Session(**args)
        _session.rewound = False
    elif action == "command":
        _session.command(r["name"], **args)
    elif action in ("view", "find", "row_of"):
        return json.dumps({"result": getattr(_session, action)(**args)})
    elif action == "pause":
        _session.plan = []
    if _session.run_slice():
        return json.dumps({"state": _session.state()})
    return json.dumps({"running": True, "count": _session.count})
