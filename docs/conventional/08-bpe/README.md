# Exercise 08: Tokens from Pieces

## Intro

In Exercise 07, all but 1,000 words had to become `<unk>`. Whole words make
poor tokens, for two reasons:

- **There are too many.** The transcripts have 23,256 different ones, and a
  network needs a score for each of them.
- **New ones keep turning up.** In Exercise 04, 1,820 of the test tokens were
  words that never occur in the training text. A word model can say nothing
  about them.

Single characters have neither problem. But they make the text almost four
times longer, and a model would first have to learn to spell.

Real LLMs use something in between: **byte pair encoding**, or **BPE**.

1. Start with single characters.
2. Find the two neighbouring tokens that occur together most often, and
   **join** them into one new token.
3. Do it again, and again.

Here is one join with small numbers. Imagine that the text has only three
different words:

```text
5 times  h o w
3 times  h o t
2 times  n o w

h+o   5 + 3 = 8   <- most often: join it
o+w   5 + 2 = 7
o+t   3
n+o   2

5 times  ho w
3 times  ho t
2 times  n o w
```

Then count again. Now `ho`+`w` is the most frequent pair, with 5, so `how`
becomes a token.

Frequent words soon become a single token. Rare words are spelled from a few
pieces, so no word is ever unknown.

You need Exercises 01 (characters, and text to IDs and back) and 02 (words).

## Input

Put two files into a folder named `data`:

- `friends.txt`, the
  [Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt)
  from Exercises 02 to 07. If you don't have it yet:

  ```bash
  mkdir -p data
  curl -L -o data/friends.txt \
    https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt
  ```

- [tokens.json](../../assets/tiny-gpt/tokens.json) (28 KB): a list of joins
  that we learned for you. You need it from step 3 on.

Use the text unchanged, and take these two parts of it:

```python
text = open("data/friends.txt", encoding="utf-8").read()

train = text[:4198335]     # the text to learn the tokens from
test = text[4419277:]      # the test text of Exercise 04
```

The part in between is left out. Exercise 11 used it to check its GPT during
training, and you are about to build the tokens of that GPT.

**Libraries:** none. Python's `json`, `re` and `collections.Counter` are enough.

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

## Task

### 1. Cut the text into pieces

First, the text is cut into **pieces**. A piece is one of these:

- a word, with the space before it if there is one;
- punctuation, with the space before it if there is one;
- a single whitespace character, such as a line break.

```python
PIECE = r" ?\w+| ?[^\w\s]+|\s"
```

Write `pieces(text)`. It returns a `Counter` that says how often each piece
occurs.

**The space belongs to the word.** So `·how` and `how` are different
pieces, and will be different tokens. On this page, a dot in a token stands for
a space.

### 2. Learn the first 50 joins

Write `learn(text, n_merges)`. It returns a list of `n_merges` pairs. Every
piece starts as a list of single characters. Then, for each join:

1. **Count** every pair of neighbouring tokens inside every piece. If a piece
   occurs 100 times in the text, its pairs count 100 times. Joins never cross
   from one piece into the next.
2. **Choose** the most frequent pair. If two are equally frequent, take the
   larger one in Python's order:

   ```python
   best = max(pairs, key=lambda pair: (pairs[pair], pair))
   ```

3. **Join** that pair everywhere, from left to right.

Learn 50 joins from `train`. This takes a few seconds, because you only have to
go through the *different* pieces.

### 3. Encode

All 1,906 joins would take a few minutes, so use our list from here on:

```python
import json

with open("data/tokens.json") as f:
    saved = json.load(f)

vocab = list(saved["chars"]) + [a + b for a, b in saved["merges"]]
token_id = {token: i for i, token in enumerate(vocab)}
rank = {tuple(pair): i for i, pair in enumerate(saved["merges"])}
```

`vocab` has 2,000 tokens: the 94 characters of the training text, then one for
every join, in the order they were learned. A token's place in the list is its
ID. `rank` says when a pair was learned: 0 is the first.

Compare the first 50 pairs in `saved["merges"]` with yours. They should be the
same.

Write `encode(text)`, which returns a list of token IDs. For each piece:

1. Start with its characters.
2. Of all neighbouring pairs, find the one that was learned **earliest**, and
   join it.
3. Repeat until no pair is left that was ever learned.

### 4. Decode

Write `decode(ids)`, which turns the IDs back into text. The tokens already
contain their spaces.

### 5. Measure

Encode the test text. How many characters does a token stand for, on average?

Compare that with the word tokens of Exercise 04, `re.findall(r"\w+|[^\w\s]", test)`.
Count a word as unknown if it doesn't occur in Exercise 04's training text,
`text[:4419277]`.

## Check your answers

Use your code to answer:

1. How many different characters does the training text have? How many pieces,
   and how many different ones? Which five are the most common?
2. What are the first 10 joins, and the 50th?
3. Which tokens do `Joey: Hey, how you doin?` and `Ross and Chandler` become?
4. Which tokens do `·Pivot`, `·PIVOT`, `·inhospitable` and `·Joshuasphone`
   become? Each starts with a space, not a dot. The last one is a word that Exercise 11's
   GPT made up.
5. How many tokens does the test text have, and how many characters does each
   stand for? How does that compare with words? Does decoding give exactly the
   same text back?

<details>
<summary>Answers</summary>

1. 94 characters. There are 1,135,811 pieces, 23,871 different ones. The most
   common: `,` 56,615, `:` 56,382, the line break 56,164, `.` 49,799 and `·I`
   24,615.
2. The first 10, with a dot for every space:

   ```text
   · t    h e    · a    i n    o u    h a    · w    o n    · s    r e
   ```

   The 50th is `s` + `t`. All 50 are the same as in `tokens.json`. If yours
   differ from the start, check that you count each pair as often as its piece
   occurs.
3. The first line becomes 9 tokens, and the second becomes 3. The dots are
   spaces:

   ```text
   Joey  :  ·Hey  ,  ·how  ·you  ·do  in  ?
   Ross  ·and  ·Chandler
   ```

   If `Ross` falls apart into `R`, `os` and `s`, you joined the first pair you
   found instead of the one learned earliest.
4. Every word can be written:

   | Word | Tokens |
   |---|---|
   | `·Pivot` | `·P` `i` `v` `ot` |
   | `·PIVOT` | `·P` `I` `V` `O` `T` |
   | `·inhospitable` | `·in` `ho` `s` `p` `it` `able` |
   | `·Joshuasphone` | `·J` `oshu` `as` `p` `hone` |

5. The test text has 479,912 characters, and `decode(encode(test)) == test`:

   | Tokens | Length of the text | Characters per token | Unknown |
   |---|---|---|---|
   | BPE | 162,187 | 2.959 | 0 |
   | Words | 128,065 | 3.747 | 1,820 |

</details>

## What you have seen

**Tokens are learned from the text.** Nobody told the program what a word is.
It only counted neighbours, and yet it found `·you`, `Joey` and even
`·relationship`.

**Nothing is unknown.** A frequent word is one token, and a rare one takes a few
more. The price is small: about a quarter more tokens than with words, and these
include all the spaces and line breaks, which the word tokens leave out.

**These are the tokens LLMs read.** The tokens of ChatGPT are made with the same
idea, with many more joins. They start from **bytes** instead of characters, so
that every language and every emoji can be written too. Your version can only
write the 94 characters it has seen in training.

This also explains some odd mistakes. A model that reads `·how` as a single
number doesn't see the letters in it, so questions about spelling are harder
than they look.

## Where next

Now every text can be written with only 2,000 tokens, and no `<unk>`. What the
model still needs is more context. In
[Exercise 09: A Window of Vectors](../09-window-of-vectors/), a network reads 8
of these tokens at once.

[Exercise 11: Tiny GPT](../11-tiny-gpt/) also uses exactly these 2,000 tokens.

## Extra exercises

- **E1. Fewer joins.** Use only the first 500 or 1,000 joins of the list. How
  long does the test text get? (200,276 and 177,459 tokens.) Why do the first
  joins help so much more than the last ones?
- **E2. Why the space goes in front.** Take both ` ?` out of `PIECE`, so that
  every space is a piece of its own, and learn 1,906 new joins. This takes a few
  minutes. The test text now needs 235,668 tokens instead of 162,187. Where do
  the extra ones come from?
- **E3. Count again.** Redo Exercise 04's model with 1 token of context on BPE
  tokens. Train it on `text[:4419277]`. The perplexity falls from 95.3 to
  about 62. Why doesn't that mean the model got better? For a fair comparison, use
  **bits per character**: `log2(perplexity)`, times the number of tokens, divided
  by the number of characters. You should get about 2.02. What does the same
  formula leave out if you use it on word tokens?
