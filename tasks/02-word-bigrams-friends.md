# Task: Build the Exercise 02 pages on Friends transcripts

## Goal

Rebuild Exercise 02 (Word Bigrams) on transcripts of the TV series *Friends*
instead of Tiny Shakespeare, in both tracks of the site:

- **Conventional:** update the existing exercise page.
- **Gamified:** build Level 02, which doesn't exist yet.

The learning content stays the same: word tokens, counting bigrams,
P(next | previous) and generating text. Only the dataset and the answers
change. Exercise 01 stays on Tiny Shakespeare.

## Source

All facts below were checked on 2026-12-24.

- **File:** a single plain-text file with the transcripts of every episode,
  from the pilot to the finale, pinned to one commit:
  `https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt`
  - Repository: [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator).
    Its text comes from the fan transcripts in
    [fangj/friends](https://github.com/fangj/friends).
  - 4,899,189 bytes, 66,540 lines, plain ASCII, about 4.4 times the size of
    Tiny Shakespeare. GitHub serves it gzipped, so about 1.7 MB is
    downloaded.
  - SHA-256 of the 2026-12-24 copy:
    `7c710a073cef9f0a10143b87c979e115620ebdbe3e950ad3933831f1f01cb076`.
- **Loads from our pages.** `raw.githubusercontent.com` sends
  `access-control-allow-origin: *`, so the gamified page can `fetch()` it
  directly, just as Level 01 fetches Tiny Shakespeare.
- **Fixed version.** Because the URL names a commit, the text never changes
  and the expected answers stay valid. The only risk is the owner deleting
  the repository.
- **We don't host it.** Nothing from this file is committed to our repo.
  Both tracks point at the URL above.

### What the file contains

It is used **as-is, with no cleaning**, the same way Tiny Shakespeare keeps
its speaker names and stage directions. Besides dialogue (`Monica: …`), it
has:

- episode titles (`THE ONE WHERE MONICA GETS A NEW ROOMATE …`);
- credits (`Written by: …`, `Transcribed by: …`);
- scene headings (`[Scene: Central Perk, …]`);
- stage directions (`(They all stare, bemused.)`).

### Licence and credit

The repository has no licence, and the dialogue is Warner Bros.' work. We
only link to the file and never redistribute it.

**Credit line for both pages:** *Transcripts from
[uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

## Reading the text in exercises

Conventional learners download the file once:

```bash
curl -L -o data/friends.txt \
  https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt
```

```python
with open("data/friends.txt", encoding="utf-8") as f:
    text = f.read()
```

The rest is unchanged from the current Exercise 02:

- Token rule: `re.findall(r"\w+|[^\w\s]", text)`, keeping upper and lower
  case.
- Vocabulary: `sorted(set(tokens))`; a token's position is its ID.
- Bigrams: every pair of neighbouring tokens, including pairs that cross from
  one line to the next. Say so in one sentence in the README.

## Expected answers

Computed from the pinned file with the token rule above. Recompute them in
the reference solution and make sure they match before publishing.

| Question | Answer |
|---|---|
| Total tokens | 1,280,648 |
| Vocabulary size | 23,256 |
| Total bigrams | 1,280,647 |
| Different bigrams | 197,128 |
| Most frequent bigram | `.` followed by `.`, 10,743 times (from `...`) |
| Second most frequent bigram | `'` followed by `s`, 10,377 times |
| Most likely token after `my` | `God`, 891 of 5,100 times, p ≈ 0.175 |
| Different tokens after `the` | 3,846 |

The next most frequent bigrams are `Rachel` `:` (8,658) and `Ross` `:`
(8,384), the speaker labels. Mention this in the README: it shows that a
model learns the format of its data, not only the words.

Use five of these as the learners' questions:

1. Total bigrams
2. Different bigrams
3. Most frequent bigram and its count
4. Most likely token after `my`, with its count and probability
5. Number of different tokens after `the`

Generation starts from the token `Joey`. Its output is shown to learners but
not checked.

## Conventional track

Files: `docs/conventional/02-word-bigrams/README.md` and
`docs/conventional/index.html`.

- **Intro.** Say that this exercise switches to a bigger, modern dataset,
  about 4.4 times the size of Tiny Shakespeare.
- **Input.** Include the `curl` command above, one sentence on where the file
  comes from, and the credit line.
- **Task.** Unchanged, except that generation starts from `Joey`.
- **Check your answers.** The five questions above, with the answers in the
  collapsed `<details>` block. Explain the `.` `.` answer there.
- **Track page.** Update the exercise card description to mention Friends.
- **Reference solution.** Update `_solutions/02-word-bigrams/` so it reads
  `data/friends.txt` and prints every number in the table above. This folder
  is local only: it is listed in `.git/info/exclude` and must never be
  committed.

## Gamified track: Level 02

New file: `docs/gamified/02-word-bigrams/index.html`.

Follow the pattern of Level 01 (`docs/gamified/01-counting-tokens/index.html`):

- Python runs in a Web Worker with Pyodide, and the page restarts the worker
  when code runs too long.
- The learner's code is editable. Locked output code runs after it and prints
  the results, and the checks read the printed output. Hints never reveal the
  expected values.
- The code is saved in the browser under its own key, for example
  `llm-hard-way/level-02/...`, with a Reset button.
- The mission card links to the source and shows the credit line.
- There's a goal animation. A simple version is enough: a short phrase split
  into word tokens, with the pairs counted.

Specific to Level 02:

- **Loading.** The page fetches the pinned URL above and passes the text to
  the code as `text`. Show progress while it loads.
- **Starter code.** It must run without errors and produce wrong answers.
  Plant three or four bugs, each one moving a different check from red to
  green once fixed. Suggestions:
  - tokenizing with `text.split()` instead of the regex;
  - pairing each token with the one two places later, for example
    `zip(tokens, tokens[2:])`;
  - dividing by the total number of bigrams instead of the number of
    bigrams that start with the previous token;
  - sorting least frequent first.
- **Checks.** The five questions above.
- **Generation.** The locked output code generates 20 tokens from `Joey` with
  a fixed random seed. The output is shown but not checked.
- **Speed.** Measure the starter code and the fixed code in Pyodide. Counting
  about 1.28 million tokens takes about a second in normal Python and will be
  slower in the browser. Raise the time limit if a correct solution gets
  close to it.
- **Other pages to update:**
  - `docs/gamified/index.html`: replace the "coming soon" note with a
    Level 02 card.
  - `docs/index.html`: change the level count on the Gamified card.
- **Cross-links.** Link the conventional and gamified versions of Exercise 02
  to each other, as Level 01 does.

## Done when

- The reference solution prints the numbers in the answers table, and both
  pages use exactly those numbers.
- Tested in headless Chrome, first locally, then on the live site:
  - the starter code fails the checks;
  - fixing the bugs one at a time turns them green;
  - the fixed code passes all five and shows the completion banner;
  - an endless loop is stopped.
- No page shows errors, and no local link is broken.
- Neither the transcript file nor `_solutions/` appears in `git status`.
- The credit line is visible on both Exercise 02 pages.

## Open questions for the owner

1. **Starting word.** Is `Joey` right for generation, or would you prefer
   another?
2. **The `.` `.` bigram.** Keep the token rule, so `...` becomes three `.`
   tokens and teaches something about tokenization, or change the rule so
   `...` is one token? The second option changes the token rule between
   exercises.
