# Task: Exercise 08, "Tokens from pieces"

## Goal

Add Exercise 08 to both tracks of the site:

- **Conventional:** `docs/conventional/08-bpe/`
- **Gamified:** `docs/gamified/08-bpe/`

Whole words have served well, but they break down:

- **Unknown words.** 1,820 test words were never seen in training, and no
  word-level model can say anything about them.
- **Too many tokens.** 23,256 distinct tokens make every output layer huge,
  so Exercise 07 had to fold all but 1,000 into `<unk>`.

Characters have neither problem, but make sequences about 3.7 times longer,
and a model has to learn spelling first.

Real LLMs use something in between: **byte pair encoding (BPE)**. Start with
characters, then again and again join the pair of neighbouring tokens that
occurs most often. Frequent words become one token, rare words are spelled
from a few pieces, and no word is ever unknown.

The learner builds exactly the tokens that Exercise 11's model reads. Their
first 50 joins must equal the first 50 lines of 11's `tokens.json`. Exercises
09–11 all use these 2,000 tokens.

What students should take away:

1. **Tokens are learned from the text**, by a simple counting rule.
2. **Spaces belong to tokens.** ` how` (with its space) and `how` are
   different tokens.
3. **Nothing is unknown.** `PIVOT` becomes ` P`, `I`, `V`, `O`, `T`.
4. **The trade-off:** the test text becomes 162,187 BPE tokens, 2.96
   characters each, against 128,065 word tokens (3.75 characters each). BPE
   has 0 unknown tokens; words have 1,820.
5. **This is what LLM tokens are.** ChatGPT, Claude and the others use the
   same idea with many more joins, on bytes instead of characters.

Needs Exercise 01 (characters, round trip) and 02 (words). The bridge from
07 is the `<unk>` problem.

## Part 1: Data and definitions

State these in the exercise text.

- **Text:** the pinned *Friends* transcript.
- **Training text:** `text[:4198335]`. That is Exercise 04's training part
  without its last 5%, which Exercise 11 kept for checking its model during
  training. This is the text 11's tokens were learned from.
- **Test text:** `text[4419277:]`, Exercise 04's test part.
- **Pieces:** `re.findall(r" ?\w+| ?[^\w\s]+|\s", text)`. Each piece is a
  word with the space before it, punctuation with the space before it, or
  one whitespace character. Joins never cross pieces.
- **Characters:** `sorted(set(training text))`: 94 characters.
- **Learning one join:**
  - Count every pair of neighbouring tokens inside every piece, weighted by
    how often the piece occurs.
  - Take the most frequent pair; **ties go to the larger pair** in Python's
    tuple order, `max(pairs, key=lambda p: (pairs[p], p))`.
  - Join it everywhere, left to right, without overlaps.
- **Encoding a piece:**
  - Start from its characters.
  - Repeatedly join the neighbouring pair that was learned **earliest**, one
    occurrence at a time, until no learned pair is left.
  - Exercise 11's given `encode` does exactly this: reuse it as the
    reference.
- **Decoding:** join the token strings with nothing in between.
- **The full list:**
  - `_solutions/11-tiny-gpt/tokens.json` holds the 94 characters and 1,906
    joins, 2,000 tokens in all.
  - It was made by a faster version of the same method, which also skips a
    pair whose joined string already exists.
  - Its first 200 joins are identical to the simple method's. Learners learn
    only the first 50 and then load the file.

## Part 2: The exercise

### Functions

| Function | Returns |
|---|---|
| `pieces(text)` | `Counter` of pieces. |
| `learn(text, n_merges)` | List of `n_merges` pairs, as defined. |
| `encode(text)` | List of token IDs, using the full list from `tokens.json`. |
| `decode(ids)` | Text. |

### Steps and answers

1. **Pieces.** 94 characters. The training text has 1,135,811 pieces, 23,871
   different. Most common: `,` 56,615, `:` 56,382, line break 56,164, `.`
   49,799, ` I` 24,615.
2. **Learn.** The first 10 joins: `(' ', 't')`, `('h', 'e')`, `(' ', 'a')`,
   `('i', 'n')`, `('o', 'u')`, `('h', 'a')`, `(' ', 'w')`, `('o', 'n')`,
   `(' ', 's')`, `('r', 'e')`. The 50th is `('s', 't')`. All 50 equal the first
   50 of `tokens.json`.
3. **Encode.** `Joey: Hey, how you doin?` becomes 9 tokens: `Joey`, `:`,
   ` Hey`, `,`, ` how`, ` you`, ` do`, `in`, `?`. Decoding gives the text back.
4. **Nothing is unknown.**

   | Word | Tokens |
   |---|---|
   | ` Pivot` | ` P`, `i`, `v`, `ot` |
   | ` PIVOT` | ` P`, `I`, `V`, `O`, `T` |
   | ` inhospitable` | ` in`, `ho`, `s`, `p`, `it`, `able` (the first test words) |
   | ` Joshuasphone` | ` J`, `oshu`, `as`, `p`, `hone` (a word Exercise 11's model invented) |
5. **The test text:** 479,912 characters.

   | Tokens | Count | Characters per token | Unknown |
   |---|---|---|---|
   | BPE, 2,000 | 162,187 | 2.959 | 0 |
   | Words (Exercise 04) | 128,065 | 3.747 | 1,820 |

   `decode(encode(test)) == test` holds. The longest tokens include
   ` relationship`, ` Transcribed` and ` understand`. The most common are the
   line break, `:` and `,`.

Reference: `_solutions/08-bpe/solution.py` (local only, already written):
`python3 _solutions/08-bpe/solution.py data/friends.txt _solutions/11-tiny-gpt/tokens.json`.

**Measured in headless Chrome** with Pyodide v314.0.8: 50 joins take 4.3 s;
reading and splitting the text takes 0.6 s. All 1,906 would take minutes,
which is why the file is given.

**Extra exercises:**

- **E1. Fewer or more joins.** Use only the first 500 or 1,000 joins of the
  file. How long does the test text get?
- **E2. Why the space goes in front.** Change the piece rule so the space is
  its own piece. What happens to the number of tokens?
- **E3. Count again.** Redo Exercise 04's bigram on BPE tokens. Why can't its
  perplexity be compared with 04's directly? Compare bits per character
  instead.

### Conventional track

`docs/conventional/08-bpe/`: README and `index.html` shell, with the usual
sections. No libraries needed. Learners download `tokens.json`; until the
licence question of Exercise 11 is settled, it must not be published (see
"Before this can be published").

### Gamified track

`docs/gamified/08-bpe/index.html`, on the shared runtime, without NumPy.
`tokens.json` is loaded with the `files` option that Exercise 11 added to
`level.js`. The starter runs on the first try and has five planted bugs, each
breaking its own check first. Verify this. Suggestions:

| Bug | Check it breaks first |
|---|---|
| The piece rule has no ` ?`, so spaces become their own pieces | 1. Pieces |
| `learn` counts each pair once per piece, not times the piece's count | 2. Learn |
| `encode` joins the first pair it finds, not the earliest learned | 3. Encode |
| `decode` puts a space between tokens | 4. Nothing is unknown (the round trip fails) |
| Characters per token is computed as tokens / characters | 5. The test text |

Check 3 shows only the token strings, so check 4 is the first to test
decoding.

### "Tokenizer playground" panel

Unlocks when all checks pass, and locks again when the code changes. It uses
the learner's `encode` and `decode`.

- **Text box:** any text. Show it as coloured tokens, with each token's ID on
  hover, and the number of tokens and characters per token.
- **Joins slider:** from 0 to 1,906. At 0 every character is a token; moving
  right, the tokens grow into word pieces and words.
- **Words view:** the same text as whole-word tokens, with unknown words, those
  not in the training text, marked in red.

## Before this can be published

`tokens.json` was learned from the transcripts, like Exercise 11's weights.
It holds no text passages, but it's covered by the same licence question as
the weights. Keep it out of git until the owner decides.

## Other pages

- Add an 08 card to both track pages and update the counts on the home page.
  The "coming later" note becomes 09–10.
- Exercise 07 ends pointing to 08; 08 ends pointing to 09.
- Exercise 11 no longer needs to introduce BPE from scratch. Its "What is
  given" part can say "the tokens of Exercise 08".
- The two versions of 08 link to each other.

## Done when

- The reference solution prints every answer above, and both tracks show the
  same numbers.
- In headless Chrome:
  - the starter fails all five checks;
  - fixing the bugs one at a time turns them green in order;
  - the panel works, including the joins slider;
  - an endless loop is stopped;
  - step-through works.
- The other levels still pass.
- No page shows errors, and no local link is broken.
- Neither `data/` nor `_solutions/` appears in `git status`.
