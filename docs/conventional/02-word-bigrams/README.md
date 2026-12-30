# Exercise 02: Word Bigrams

## Intro

In Exercise 01 every token was picked with no idea of what came before, so
the generated text was random letters. Now the model gets one token of
context: it learns which token tends to follow which.

A **bigram** is a pair of tokens that stand next to each other in the text.
By counting bigrams you can answer questions like "what usually comes after
*my*?" and generate text one token at a time.

This time the tokens are **words**, not characters, and the text is bigger
and more modern: the transcripts of all ten seasons of the TV series
*Friends*, about 4.4 times the size of Tiny Shakespeare.

## Input

**Dataset:** [Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt):
one plain-text file with every episode from the pilot to the finale, about
4.9 MB and 66,500 lines. The link names a fixed commit, so the file never
changes and the answers below stay valid.

```bash
mkdir -p data
curl -L -o data/friends.txt \
  https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt
```

```python
with open("data/friends.txt", encoding="utf-8") as f:
    text = f.read()
```

Use the whole file, unchanged. Like Tiny Shakespeare, it keeps more than the
dialogue: episode titles, credits, scene headings in `[...]`, stage
directions in `(...)` and a speaker name before every line (`Monica: ...`).

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

## Task

**Token rule:** split the text with this regular expression, and keep upper
and lower case as they are:

```python
tokens = re.findall(r"\w+|[^\w\s]", text)
```

A word becomes one token, every punctuation mark becomes its own token, and
spaces and line breaks are dropped. For example, `"Hello, world!"` becomes
`["Hello", ",", "world", "!"]`, and `"it's"` becomes `["it", "'", "s"]`.

1. **IDs.** Build the vocabulary with `sorted(set(tokens))` and give each
   token its position as an ID, as in Exercise 01. Convert the token list to
   a list of IDs.
2. **Count bigrams.** A bigram is every pair of neighbouring tokens:
   `(tokens[0], tokens[1])`, `(tokens[1], tokens[2])`, … up to the last
   token. Pairs that cross from one line to the next count too, because the
   token list has no line breaks. Count how many times each pair occurs.

   Do not use a `V × V` array: with this vocabulary it would have over 540
   million cells, almost all of them zero. Store only the pairs that actually
   occur, for example in a dictionary.
3. **Next-token probabilities.** For a token `a`, the probability that `b`
   comes next is:

   ```text
   P(b | a) = count(a, b) / (number of bigrams that start with a)
   ```

   For any `a`, these probabilities must add up to 1. Write a function that
   takes a token and prints its 5 most likely next tokens with counts and
   probabilities.
4. **Generate.** Start from the token `Joey`. Pick the next token at random,
   weighted by `P(next | current token)`, then repeat from the new token.
   Generate 30 tokens and print them joined with spaces. If a token has no
   next token, stop.

## Check your answers

Use your code to answer:

1. How many bigrams are there in total?
2. How many different bigrams are there?
3. Which bigram is the most frequent, and how many times does it occur?
4. Which token most often follows `my`? How many times, and with what
   probability?
5. How many different tokens follow `the`?

<details>
<summary>Answers</summary>

1. 1,280,647: one fewer than the number of tokens (1,280,648).
2. 197,128. That is about 0.04% of the 540,841,536 pairs that are possible
   with this vocabulary (23,256 tokens).
3. `.` followed by `.`: 10,743 times. It comes from the three dots `...`,
   which the token rule splits into three `.` tokens, so each `...` gives
   two `.` `.` bigrams. Second is `'` followed by `s` (10,377 times), from
   words like `it's`.

   Next come `Rachel` `:` (8,658) and `Ross` `:` (8,384): the speaker names
   at the start of each line. The model learns the format of its data, not
   only the words, so your generated text will contain speaker names too.
4. `God`: 891 of the 5,100 bigrams that start with `my`, probability about
   0.175. Lowercase `god` is a different token and comes second.
5. 3,846 different tokens.

</details>

Your generated text should now be made of real words, with speaker names,
colons and stage directions in roughly the right places. Short stretches of
it may almost make sense, but whole sentences still won't: the model only
ever looks one token back.

## Where next

You have a model, but so far you have mostly read its statistics. And `my` alone
can be followed by 1,111 different tokens. Which one should the model
say? Always the most likely one, or sometimes another? In
[Exercise 03: Ask the Model](../03-ask-the-model/) you ask it for the next token,
and control how it chooses.
