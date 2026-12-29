# Report: a pre-trained tiny GPT for Exercise 11

Measured on 28 December 2026. Task: [11-evaluate-pretrained-gpt.md](11-evaluate-pretrained-gpt.md).

## 1. Recommendation

**The option works. Use BPE with 2,000 tokens and a 1.06 M-weight model: 4
layers, 128 numbers per token, 4 heads and a context of 64 tokens** (about
190 characters). It trains in 6 minutes on this machine, clearly beats the best
counting model, downloads as 2.1 MB, and writes 200 tokens in about 9 s with plain
NumPy in the browser.

**Before publishing the weights, decide the licence question.** The model
didn't copy long passages in our tests, but it is still trained on
copyrighted transcripts.

## 2. All runs

Bits per character on Exercise 04's test text; lower is better. Two scores are
needed, because Exercise 04's 1.640 leaves out whitespace and the spelling of
unknown words:

- **Everything:** every character is paid for. To compare fairly, I charged
  the counting model for unknown-word spelling (+0.115) and whitespace
  (+0.050), using simple counting models. Its score becomes **1.805**.
- **Without whitespace:** closest to Exercise 04's own score of **1.640**.

| Tokens | Size | Weights | Training | Everything | Without whitespace | Download (float16) | Plain, per token | With cache, per token |
|---|---|---|---|---|---|---|---|---|
| *Counting, 2 tokens of context* | | | | *1.805* | *1.640* | | | |
| Characters | S | 0.11 M | 69 s | 2.064 | 1.905 | 0.22 MB | 6 ms | 0.4 ms |
| Characters | M | 0.82 M | 347 s | 1.692 | 1.558 | 1.64 MB | 85 ms | 1.8 ms |
| BPE 1,000 | S | 0.17 M | 64 s | 1.790 | – | 0.34 MB | 8 ms | 0.4 ms |
| BPE 1,000 | M | 0.94 M | 321 s | 1.574 | – | 1.88 MB | 93 ms | 1.9 ms |
| BPE 1,000 | L | 5.06 M | 761 s | 1.541 | – | 10.1 MB | 1,161 ms | 10 ms |
| BPE 2,000 | S | 0.23 M | 86 s | 1.706 | – | 0.46 MB | 10 ms | 0.4 ms |
| BPE 2,000 | M | 1.07 M | 372 s | 1.549 | – | 2.13 MB | 107 ms | 2.0 ms |
| **BPE 2,000** | **M, context 64** | **1.06 M** | **376 s** | **1.549** | – | **2.12 MB** | **50 ms** | **1.7 ms** |
| Words, 5,000 | S | 0.42 M | 117 s | about 1.68 | 1.626 | not exported | – | – |

- BPE tokens contain spaces, so BPE has no "without whitespace" score. The
  chosen model's 1.549 beats even 1.640, although it also predicts whitespace.
- The word score includes 0.307 for spelling `<unk>` with a character model.
  The matching counting score, with spelling, is 1.755.
- **Training memory:** 1.1 GB on the GPU (2.2 GB for L), plus 0.4–0.6 GB for
  Python. All runs together took about 45 minutes.
- **Repeatability:** the same seed gives slightly different weights on `mps`
  (1.706 and 1.705), and another seed gave 1.707. The published file is
  therefore identified by its sha256, not by retraining.

### In the browser

Headless Chrome, Pyodide 314.0.8, NumPy 2.4.6, chosen model:

| Measure | Result |
|---|---|
| Weights | float32 4.23 MB (3.93 MB gzipped), float16 2.12 MB (1.95 MB) |
| NumPy download | 2.9 MB, on top of about 6.2 MB for Python itself |
| Starting Python, then NumPy | about 1.2 s, then 0.5 s |
| Fetching and unpacking the weights | under 0.05 s, from a local server |
| Writing 200 tokens | **8.8–9.2 s plain** (three runs), 0.35–0.37 s with a cache |
| Python memory | 54 MB (31 MB before NumPy and the model) |

Python and NumPy times come from this machine and connection. A learner's
first visit also depends on their network.

### Agreement with PyTorch

| Weights | Largest probability difference | Limit | Same greedy text for 100 tokens |
|---|---|---|---|
| float32 | 0.0000035 | 0.0001 | yes |
| float16 | 0.00077 | 0.01 | yes |

Float16 doesn't change the test score (1.549 both ways). It can flip a
near-tie: the character M model's greedy text changed after 40 tokens with
float16, but not with float32.

## 3. Samples

Temperature 0.8, start `Joey:`, the first sample of each.

**Counting model, 2 tokens of context**

> Joey : ( sees them kissing . ) ( A woman emerges ) Woman : Comin ' out with
> who - whos crazy about babies ? Frank : Hi . We should always feel the same
> direction ) Phoebe : Hey ! Eric : Oh , it ' s not bad to look for Chandler
> and Joey ' s , Rachel is on the other pregnant women seem to get married .

**Chosen model**

> Joey: Aww, can I help you? I was saying, get to see Mark (points to the
> Joshuasphone), the museum of course a, three, arent we doing the same
> thing?\
> Chandler: Could we at least get some coffee?\
> Joey: Sure. (Suddenly, he makes a sound like a face, he's not sure of that
> Joey has a little bit)\
> Joey: Got it!

The GPT reads better: speakers take turns on their own lines, brackets close,
and short replies fit. It still has no plot, sometimes invents words
("Joshuasphone"), and repeats "I'm sorry" a lot. This is my reading, not a
measurement.

## 4. Memorisation

Longest stretch found word for word in the training text, for 20 samples of
500 characters each. All text was compared as tokens joined by single spaces.

| Text | Median | Longest |
|---|---|---|
| Real *Friends* dialogue from the test text | 30 characters | 79 |
| Counting model | 38 | 60 |
| **Chosen model** | **31** | **63** |
| BPE 1,000, L | 34 | 60 |

The chosen model copies no more than new real dialogue happens to share with
the training text. Its longest copy is a stage direction: "CLOSING CREDITS
[Scene: Monica and Rachel's apartment."

As a harder test, I gave it 100 real training passages of 32 tokens and let it
continue greedily. It never matched the original for more than 27 characters.
On unseen passages the longest match was 17.

This shows no long copying in these tests. It doesn't prove there is none, and
it doesn't answer the licence question.

## 5. Exercises 09 and 10

**Use our weights there too.** I wrote both models in NumPy with gradients by
hand, using BPE 1,000, and trained them:

| Model | 60 s in the browser | 90 s natively | Counting |
|---|---|---|---|
| 09: window of 8 tokens, 0.19 M weights | 2.23 | 1.86 | 1.805 |
| 10: one attention head, 32 tokens, 0.14 M weights | 2.40 | 1.90 | 1.805 |

A minute in the browser is enough to watch the score improve, but the model
stays far behind counting. Even natively, 90 s doesn't catch up. One option is
a short training run in the browser to show learning, then our weights for
writing text. Neither model was tuned, and their weights still need a proper
training run.

## 6. What it means for the course

**Tokens: BPE, 2,000.** At the same size it beats characters clearly, needs no
`<unk>`, and keeps line breaks, so the text looks like a script. The cost is
that learners need to meet BPE before Exercise 11. Exercises 02–05 use whole
words, so their scores can't be compared directly with later ones. Use the
"everything" score, or explain the difference.

**Open problems:**

1. **Licence.** Can we publish weights trained on these transcripts?
2. **Speed on slower machines.** About 9 s is on an M2, close to the 10 s limit.
   BPE 2,000 at size S takes 1.9 s and still beats counting (1.706), so it is
   a good fallback. The cache is about 25 times faster and could be a later
   step in the exercise.
3. **Step-through debugging** hasn't been tried with NumPy arrays of this size.
4. **More training could still help.** Validation loss was still falling
   slowly when the runs ended.

## Repeating this

Everything is in `_solutions/11-tiny-gpt-eval/` (local only):

- `run_all.sh` trains all models, and `export.py` writes the weights.
- `baseline.py` and `memorise.py` give the counting and memorisation results.
- `browser.mjs` runs the Chrome measurements.
- `runs/` holds settings, loss curves and three samples per run.
- `weights-sha256.txt` lists the hash of every weight file.

**Settings:** Python 3.12.15, PyTorch 2.16.0, NumPy 2.5.5. AdamW, learning rate
0.002 falling to 0.0001, dropout 0.1, seed 1. The chosen model ran 5,000 steps
of 128 windows. The last 5% of the training text was used for validation.

**Chosen weights, sha256:**

- float16: `c6e14ee86c9885b395e1b8ec0c6e31dadd10a932489c2c530766119a6f8ecfcd`
- float32: `a16198d0addb18fe5284b033dd8020b401e8bb8892dcc756fb795592c6b89efa`

**The prototype** is [prototype-tiny-gpt.html](prototype-tiny-gpt.html). It
must be served, not opened as a file: run `python3 -m http.server 8001` in the repo
root and open `http://localhost:8001/tasks/prototype-tiny-gpt.html`. The
NumPy model is in [gpt.py](prototype-tiny-gpt/gpt.py).
