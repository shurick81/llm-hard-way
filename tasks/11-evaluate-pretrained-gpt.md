# Task: Evaluate a pre-trained tiny GPT for Exercise 11

## The question

Exercise 11 ("Tiny GPT") should let learners write a transformer and see it
write *Friends*-like text. Training one in the browser is too slow: Pyodide
has NumPy but no PyTorch, one thread, and gradients would be written by hand.

**The option to evaluate:** we train the model ourselves, on the owner's
machine with PyTorch, and publish the weights. In the browser, the learner's
own NumPy code runs the model with those weights. It doesn't train it.

This task is an **evaluation, not the build**. It answers whether the option
works, at what model size, with which tokens, and at what cost. The result is
a short report with measurements and a recommendation, plus a working
prototype page. Nothing is committed.

## What to find out

The report must answer each question with numbers:

1. **Quality.**
   - Does a model we can train here beat Exercise 04's best counting model on
     the same test text?
   - Does its generated text read better than the trigram's?
2. **Training cost.** How long does it take on this machine, and how much
   memory does it use?
3. **Browser cost.**
   - How large are the weights to download?
   - How long does loading take?
   - How long does generating one token take with the NumPy forward pass in
     Pyodide?
   - How much memory does it use?
4. **Correctness.** Does the NumPy forward pass give the same probabilities as
   PyTorch?
5. **Tokens.** Characters, subword tokens (BPE) or whole words? Which works
   best given 1 to 4?
6. **Memorisation.** Does the model reproduce long passages of the transcript
   word for word? It is trained on copyrighted fan transcripts, and the weights
   and its output would be public.
7. **Reuse.** Can Exercises 09 (fixed window of vectors) and 10 (attention)
   use the same approach?

## Machine and setup

- **Machine:** Apple M2, 8 GB memory, 8 cores. PyTorch can use the GPU through
  `mps`.
- **Python:** the system Python is 3.9.6 without PyTorch. **Don't install
  into it.** Create a virtual environment with a current Python (for example
  with `uv` or Homebrew) inside the private work folder.
- **Work folder:** `_solutions/11-tiny-gpt-eval/`. `_solutions/` is listed in
  `.git/info/exclude`, so scripts, the virtual environment, checkpoints and
  logs stay out of git. Put the report in `tasks/11-evaluation-report.md` and
  the prototype page in `tasks/prototype-tiny-gpt.html`, like the other
  prototypes. Weights used by the prototype go next to it in a
  `tasks/prototype-tiny-gpt/` folder.
- **Time box:** at most about 2 hours of training runs in total. Leave the
  machine usable; 8 GB is tight, so watch memory.
- **Pin and record:**
  - versions of Python, PyTorch and NumPy;
  - random seeds;
  - training settings;
  - the sha256 of every weight file.

  A run must be repeatable from its script.

## Data and the baseline

- **Text:** the pinned *Friends* transcript of Exercises 02–05,
  `https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt`,
  whole and unchanged. It is 4,899,189 bytes, so check that size.
- **Split, the same as Exercise 04:**
  - Tokens are `re.findall(r"\w+|[^\w\s]", text)`, and
    `cut = int(len(tokens) * 0.9)`.
  - The test text starts where token `cut` starts: character 4,419,277,
    which leaves 479,912 test characters.
  - Everything before it is training text. Never train on the test text.
  - For tuning, split off the last part of the training text as validation.
- **The score: bits per character** on the test text, the sum of
  `−log2 P(token)` over all test tokens, divided by 479,912. Unlike perplexity,
  it can be compared across token types.
- **Baseline, from Exercise 04** (the reference solution
  `_solutions/04-more-context/solution.py`, λ = 0.6):

  | Model | Perplexity per word token | Bits per character |
  |---|---|---|
  | 1 token of context | 95.3 | 1.754 |
  | 2 tokens (best) | 70.8 | **1.640** |
  | 4 tokens | 82.2 | 1.697 |

  **Caveat to state in the report:** the word-token baseline never has to
  predict spaces and line breaks, because the token rule drops them. A
  character model must predict them, which slightly favours the baseline.
  Either score the character model the same way (only non-space
  characters), or report both.

## Models to try

A small GPT in PyTorch, written plainly. Karpathy's nanoGPT (MIT licence) is a
good reference: token and position vectors, transformer blocks with
multi-head attention, layer norm, a feed-forward layer, and an output layer.
Keep the code simple enough to become the reference for the learners' NumPy
version.

Try at least this grid, and stop early where a direction clearly fails:

| Tokens | Vocabulary | Sizes to try |
|---|---|---|
| Characters | about 100 | S, M |
| BPE trained on the training text | 1,000 or 2,000 | S, M, and L if time allows |
| Words, top N + `<unk>` | 5,000 | S only, to see if it's worth it |

| Size | Layers | Numbers per token | Heads | Context | About |
|---|---|---|---|---|---|
| S | 2 | 64 | 4 | 64 | 0.1–0.4 M weights |
| M | 4 | 128 | 4 | 128 | 1 M weights |
| L | 6 | 256 | 8 | 256 | 5 M weights |

Notes:

- **Word tokens:** 1,820 test tokens never occur in training, so a
  word-level model needs `<unk>`. Score `<unk>` fairly, for example by
  spelling unknown words with a character model, or report the bias.
- **BPE:** write a small trainer as in Karpathy's tokenizer lecture, or use a
  library. Either way, record the merges file, since the browser must use the
  same tokens.
- **For every run, record:**
  - the weight count;
  - training time;
  - peak memory;
  - the loss curves for training and validation;
  - test bits per character;
  - three samples of 300 characters from the same start, `Joey :`, at
    temperature 0.8.

## The browser side

Build `tasks/prototype-tiny-gpt.html`. It uses Pyodide with NumPy, the same
version as `docs/assets/level.js`, and needs nothing else.

- **Export:** weights as plain little-endian float32 `.bin` files plus a JSON
  manifest of names and shapes. Also try float16 for download size, and check
  that its quality loss is negligible.
- **Forward pass:** a plain NumPy implementation of the same model, written as
  a learner would write it: no tricks that hide the idea. A cache of keys and
  values for generation is fine as a measured option, but report the plain
  version too.
- **Agreement:** on 5 fixed inputs, the maximum absolute difference of the
  output probabilities between PyTorch and NumPy is below 1e-4, or below 1e-2
  with float16. Also, greedy text from both is identical for 100 tokens.
- **Measure in headless Chrome**, on the same machine:
  - download size, compressed and not;
  - time to load NumPy and the weights;
  - time per generated token at full context;
  - memory.
- **Usability:** can the page write 200 tokens in an acceptable time, about
  10 s at most? If not, which size can?

## Memorisation check

For the chosen model, generate 20 samples of 500 characters each from
different starts. For each sample, find the longest stretch that appears word
for word in the training text, and report the distribution. Compare it with
how long a stretch the trigram from Exercise 04 copies. If the model copies
long passages, say how long, and what would reduce it: a smaller model, fewer
training steps, or dropout.

## Report

`tasks/11-evaluation-report.md`, short, for the owner:

1. **Recommendation** in two or three sentences: which tokens, which size, and
   whether the option works.
2. **A table of all runs:**
   - tokens;
   - size;
   - weights;
   - training time;
   - peak memory;
   - test bits per character against the baseline of 1.640;
   - download size;
   - time per token in the browser.
3. **Samples** from the baseline trigram and the best model, side by side.
4. **Memorisation** results.
5. **What it means for Exercises 09 and 10:** can they train in the browser,
   or should they also use our weights?
6. **What it means for the course's token choice**, and the open problems.

## Done when

- Every question in "What to find out" has a measured answer in the report.
- The prototype page loads the chosen model in headless Chrome, writes text
  from a start the user types, and agrees with PyTorch as defined above.
- Training is repeatable from the scripts in `_solutions/11-tiny-gpt-eval/`.
- Nothing is committed, and neither `data/` nor `_solutions/` appears in
  `git status`.

## Not in scope

- Building the Exercise 11 pages, starter code, bugs or checks.
- Hosting weights anywhere other than the prototype folder.
- Deciding the licence question for publishing weights trained on the
  transcript. The report only raises it, with the memorisation results.
