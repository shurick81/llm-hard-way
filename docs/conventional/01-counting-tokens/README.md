# Exercise 01: Counting Tokens

## Intro

A language model's job is to answer one question: *what comes next?*
Before any neural networks or vectors, the simplest answer is to count how
often things appear in a large amount of text.

In this exercise every single character is a token. You give each one an
integer ID, count how often each ID appears, and use those counts as your
first (very dumb) language model.

## Input

**Dataset:** [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt):
a single plain-text file of Shakespeare's plays, about 1 MB and 40,000 lines.

```bash
mkdir -p data
curl -L -o data/tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Read the whole file as UTF-8 and use it exactly as it is: do not lowercase
it, strip it or remove anything.

## Task

**Token rule:** one character = one token. That includes letters, digits,
punctuation, the space `' '` and the newline `'\n'`. Upper and lower case
are different tokens: `'A'` and `'a'` get different IDs.

1. **Vocabulary.** Collect the unique characters and sort them by Unicode
   code point (in Python: `sorted(set(text))`). A character's position in
   this list is its ID, from `0` to `V - 1`, where `V` is the vocabulary
   size.
2. **Encode and decode.** Write `encode(text) -> list[int]` and
   `decode(ids) -> str`. Check that `decode(encode(text)) == text` for the
   whole file.
3. **Count.** Count how many times each ID appears in the encoded file.
   The probability of a token is `count / total number of tokens`.
   Print:
   - the vocabulary size `V`,
   - the total number of tokens,
   - the 10 most frequent tokens with their ID, count and probability.

   Print characters with `repr()` so that `' '` and `'\n'` are visible.
4. **Generate.** Pick 200 token IDs at random, each one independently,
   using the probabilities from step 3 as weights (in Python:
   `random.choices(..., weights=..., k=200)`). Decode them and print the
   text.

## Check your answers

Use the statistics from your code to answer:

1. How many tokens are there in total?
2. How many unique tokens are there?
3. Which token is the most frequent, and how many times does it occur?
4. Which token is the second most frequent, and how many times does it
   occur?

<details>
<summary>Answers</summary>

1. 1,115,394 tokens in total.
2. 65 unique tokens.
3. The space `' '`: 169,892 times (about 15.2%).
4. The letter `'e'`: 94,611 times (about 8.5%).

</details>

Your generated text from step 4 should look like random letters, spaces
and line breaks in roughly the right proportions, but with no real words.
That is expected: this model has no memory of what came before.

## Where next

In this text, `q` is always followed by `u`. Your model can't know that: it picks
every character as if it were the first. What if it could see just one token back? That is
[Exercise 02: Word Bigrams](../02-word-bigrams/).

## Extra exercises

Now split the text into **words** instead of characters. Word tokens need
decisions that characters did not, and each decision changes the result.

- **E1. Split on whitespace.** Use `text.split()`. What is the vocabulary
  size? How many different tokens contain the word "lord"? Why?
- **E2. Punctuation as separate tokens.** Use
  `re.findall(r"\w+|[^\w\s]", text)`, so `"world!"` becomes `"world"` and
  `"!"`. Compare the vocabulary size with E1. What happens to words like
  `"don't"`?
- **E3. Lowercase.** Repeat E2 on `text.lower()`. How much smaller does the
  vocabulary get, and what information is lost?
- **E4. Round trip.** For E1 and E2, can you rebuild the original text from
  the tokens? What did each tokenizer throw away?
- **E5. Rare tokens.** For each variant, how many tokens appear only once?
  What would a model learn about them?
