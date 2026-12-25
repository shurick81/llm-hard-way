// Compares two versions of the code line by line, for highlighting changes.
//
// CodeDiff.compare(before, after) -> [{ line, removed, added }]
//   line:    where the change starts in `after`, counted from 1
//   removed: the old lines
//   added:   the new lines, as [{ text, from, to }]; from..to is the part of
//            the line that is new
window.CodeDiff = (() => {
  // How many characters two lines share at the start and at the end.
  function shared(a, b) {
    const most = Math.min(a.length, b.length);
    let start = 0, end = 0;
    while (start < most && a[start] === b[start]) start++;
    while (end < most - start && a[a.length - 1 - end] === b[b.length - 1 - end]) end++;
    return { start, end };
  }

  function added(text, removed) {
    let best = { start: 0, end: 0 };
    removed.forEach((old) => {
      const s = shared(old, text);
      if (s.start + s.end > best.start + best.end) best = s;
    });
    return { text, from: best.start, to: text.length - best.end };
  }

  function compare(before, after) {
    const a = before.trimEnd().split("\n"), b = after.trimEnd().split("\n");
    let top = 0, bottom = 0;
    while (top < a.length && top < b.length && a[top] === b[top]) top++;
    while (bottom < Math.min(a.length, b.length) - top && a[a.length - 1 - bottom] === b[b.length - 1 - bottom]) bottom++;
    const n = a.length - bottom, m = b.length - bottom;

    // same[i][j]: the most lines that a[i..n] and b[j..m] have in common.
    const same = Array.from({ length: n - top + 1 }, () => new Uint32Array(m - top + 1));
    for (let i = n - 1; i >= top; i--) {
      for (let j = m - 1; j >= top; j--) {
        same[i - top][j - top] = a[i] === b[j] ? same[i - top + 1][j - top + 1] + 1
          : Math.max(same[i - top + 1][j - top], same[i - top][j - top + 1]);
      }
    }
    const changes = [];
    let i = top, j = top;
    while (i < n || j < m) {
      if (i < n && j < m && a[i] === b[j]) { i++; j++; continue; }
      const i0 = i, j0 = j;
      while ((i < n || j < m) && !(i < n && j < m && a[i] === b[j])) {
        if (j >= m || i < n && same[i - top + 1][j - top] >= same[i - top][j - top + 1]) i++;
        else j++;
      }
      const removed = a.slice(i0, i);
      changes.push({ line: j0 + 1, removed, added: b.slice(j0, j).map((text) => added(text, removed)) });
    }
    return changes;
  }

  // Fill an element with a line's text, with its new part inside <mark>.
  function mark(node, { text, from, to }) {
    node.append(text.slice(0, from));
    if (to > from) {
      const m = document.createElement("mark");
      m.textContent = text.slice(from, to);
      node.append(m);
    }
    node.append(text.slice(Math.max(from, to)));
  }

  return { compare, mark };
})();
