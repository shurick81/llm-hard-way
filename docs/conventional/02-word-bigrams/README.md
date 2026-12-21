# Exercise 02: Word Bigrams

## Intro

In Exercise 01 every token was picked with no idea of what came before, so
the generated text was random letters. Now the model gets one token of
context: it learns which token tends to follow which.

A **bigram** is a pair of tokens that stand next to each other in the text.
By counting bigrams you can answer questions like "what usually comes after
*my*?" and generate text one token at a time.

This time the tokens are **words**, not characters.

## Input

The same file as in Exercise 01: [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt),
saved as `data/tinyshakespeare.txt`. Use the whole file, unchanged.

## Task

**Token rule:** split the text with this regular expression, and keep upper
and lower case as they are:

```python
tokens = re.findall(r"\w+|[^\w\s]", text)
```

A word becomes one token, every punctuation mark becomes its own token, and
spaces and line breaks are dropped. For example, `"Hello, world!"` becomes
`["Hello", ",", "world", "!"]`, and `"king's"` becomes
`["king", "'", "s"]`.

1. **IDs.** Build the vocabulary with `sorted(set(tokens))` and give each
   token its position as an ID, as in Exercise 01. Convert the token list to
   a list of IDs.
2. **Count bigrams.** A bigram is every pair of neighbouring tokens:
   `(tokens[0], tokens[1])`, `(tokens[1], tokens[2])`, … up to the last
   token. Count how many times each pair occurs.

   Do not use a `V × V` array: with this vocabulary it would have over 177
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
4. **Generate.** Start from the token `ROMEO`. Pick the next token at random,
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

1. 262,926: one fewer than the number of tokens (262,927).
2. 101,215. That is about 0.06% of the 177,715,561 pairs that are
   possible with this vocabulary.
3. `'` followed by `s`: 1,859 times. It comes from words like `king's`,
   which the token rule splits into `king`, `'` and `s`.
4. `lord`: 248 times, probability about 0.093.
5. 2,000 different tokens.

</details>

Your generated text should now be made of real words, and short stretches
of it should almost make sense, like *"my brother is wounded"*. Whole
sentences still won't: the model only ever looks one token back.
