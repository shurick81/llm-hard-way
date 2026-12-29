"""Prototype: turn friends-tv.org transcripts into dialogue-only text.

Starting point for scripts/build_friends_text.py (see 02-word-bigrams-friends.md).
Usage: python3 prototype_clean_friends.py <unzipped transcripts folder> <output.txt>
Prints cleaning statistics and bigram figures; writes one line of dialogue per line.
"""
import html, re, sys
from collections import Counter
from pathlib import Path

SPEAKER = re.compile(r"^([A-Z][A-Za-z0-9.'&/,\- ]{0,60}?)\s*(?:\([^)]*\)\s*)?:\s*(.*)$")
NOT_SPEAKERS = ("written by", "transcribed by", "teleplay by", "story by", "note", "additional transcribing by",
                "extended dialogue added by", "directed by")

def html_to_lines(raw):
    raw = re.sub(r"<(script|style|head)\b.*?</\1>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"\s+", " ", raw)                                 # source line breaks mean nothing in HTML
    raw = re.sub(r"<(br|/?p|/?div|/?h\d|hr)\b[^>]*>", "\n", raw, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", "", raw)).replace("\xa0", " ")
    return [re.sub(r"\s+", " ", l).strip() for l in text.split("\n")]

stats = Counter(); per_file = {}; lines_out = []; other = Counter()
def episode_key(path):
    # "101extended.htm" -> (1, 1); "1018extended.htm" -> (10, 18).
    # Plain sorted() would put season 10 first, because "1001" < "101".
    digits = re.match(r"\d+", path.name).group()
    return (int(digits[:-2]), int(digits[-2:]))

for f in sorted(Path(sys.argv[1]).glob("*.htm"), key=episode_key):
    n = 0
    for line in html_to_lines(f.read_bytes().decode("cp1252")):
        if not line: continue
        m = SPEAKER.match(line)
        if m and not m.group(1).lower().startswith(NOT_SPEAKERS) and len(m.group(1).split()) <= 6:
            speech = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", m.group(2))).strip()
            if speech:
                lines_out.append(speech); n += 1; stats["dialogue"] += 1
            else:
                stats["direction only"] += 1
        elif line[0] in "[(":
            stats["scene/direction"] += 1
        else:
            stats["other"] += 1; other[line[:70]] += 1
    per_file[f.name] = n

print("files:", len(per_file), dict(stats))
print("fewest dialogue lines:", sorted(per_file.items(), key=lambda kv: kv[1])[:6])
print("other (top 12):"); [print("  ", c, repr(t)) for t, c in other.most_common(12)]
other_long = [t for t, c in other.items() if c == 1]
print("single 'other' lines:", len(other_long), "examples:", other_long[:8])
text = "\n".join(lines_out)
Path(sys.argv[2]).write_text(text, encoding="utf-8")
tokens = re.findall(r"\w+|[^\w\s]", text)
bi = Counter(zip(tokens, tokens[1:]))
print(f"chars={len(text)} lines={len(lines_out)} tokens={len(tokens)} vocab={len(set(tokens))} distinct_bigrams={len(bi)}")
print("top bigrams:", bi.most_common(4))
for w in ("my", "the"):
    row = Counter({b: c for (a, b), c in bi.items() if a == w}); t = sum(row.values())
    print(f"after {w!r}: {len(row)} next tokens;", [(b, c, round(c / t, 3)) for b, c in row.most_common(3)])
print("leftover '(' or '[' in text:", text.count("("), text.count("["), "| ':' in text:", text.count(":"))
