# Architecture

## The problem, reframed

A *scene* is a photo of a whole look: an outfit being worn, or a styled
room. A *product* is a photo of one item. The task is: given a scene,
rank products by how well they complete the look. The ground truth is
simple and visual: the products that actually appear in the scene are
the right answers for it.

This is a **content-based** problem, not a collaborative one. There are
no users, no clicks, and no ratings in the data. The only signal is the
images themselves, so the model must learn visual compatibility.

## Two towers

```
scene image  ──►  Scene CNN  ──►  scene embedding    (64 numbers)
product image ──► Product CNN ──► product embedding  (64 numbers)
                              score = scene · product   (dot product)
```

Both towers have the **same architecture** but **separate weights**: a
scene and a product are different kinds of images, so they get their own
encoders. Each tower (`src/models.py`, `CNN`) is:

1. Four residual blocks with 16, 32, 64, then 128 filters.
   Each block: 3x3 convolution with stride 2 (halves the resolution),
   batch normalization, Swish activation, then two 1x1 convolutions
   with batch norm and Swish, plus a residual shortcut from the block
   input, then 3x3 average pooling with stride 2.
2. Global mean pooling over height and width.
3. A dense layer to `output_size` (64) numbers.

Why a dot product for the score? If the two embeddings point in the
same direction, their dot product is large; if they are unrelated, it
is small. That makes the score a *similarity* the model can learn, and
it makes serving cheap (see below).

## Training: triplet loss

For every scene-product pair, training builds **triplets**:

- **Anchor:** the scene.
- **Positive:** the product that appears in that scene.
- **Negative:** a product sampled uniformly at random from another pair.

The loss for one triplet is

```
triplet_loss = relu(1.0 + score_negative - score_positive)
```

In words: the positive must outscore the negative by a margin of 1.0,
or the model pays the shortfall. On top of that, a **regularization**
term penalizes embeddings whose length exceeds 1:

```
reg = relu(||embedding|| - 1.0)      # summed over scene, positive, negative
loss = (triplet_loss + regularization * reg) / batch_size
```

This keeps embeddings near the unit sphere, so dot products stay
comparable across items instead of drifting upward by scaling.

Other training choices, kept from the original:

- **Split:** every 10th pair (index `% 10 == 0`) is held out for
  evaluation; the rest train. No shuffling across that boundary.
- **Negatives:** 5 random negatives per positive by default.
- **Optimizer:** Adam, learning rate 1e-4 for the full run.
- **Steps:** 30,000 for the full run, batch size 16, embedding size 64,
  regularization 0.2. Checkpoints every 10,000 steps.
- **Images:** read as JPEG, resized/cropped to 512x512, normalized to
  `[-0.5, 0.5]` (pixel / 255, minus 0.5). See `src/input_pipeline.py`.

## Retrieval at serve time

Training is the expensive part; serving is cheap, and that is the
point of the two-tower design:

1. **Offline:** run `make_embeddings.py` once over the whole product
   catalog. Every product becomes one 64-number vector, stored in
   `product_embed.json`. Do the same for scenes you want to score.
2. **Online:** embed the incoming scene once (one forward pass), then
   score it against all product embeddings with a dot product and take
   the top-k (`jax.lax.top_k`). No model call per product.
3. **At scale:** replace the brute-force dot product with an
   approximate nearest-neighbour index (FAISS, ScaNN, or similar) over
   the product embeddings. The model does not change; only the lookup
   does. That is the standard production shape for two-tower retrieval,
   and it is the first item on the roadmap in the README.

## Evaluation

**Recall@k** on the held-out pairs: for each held-out scene, rank all
products and check whether the true product is in the top k (k = 10
here). The random baseline scores about `k / catalog size`, which is
near zero on a real catalog, so any real signal shows up immediately.

## What this repo changed vs. the original

- Python 3.9 / TensorFlow 2.9 / JAX 0.3.25 pins replaced with modern
  minimum versions (Python 3.11+, current JAX/Flax/Optax).
- Weights & Biases made optional and off by default; nothing in the
  notebook or the scripts requires an account.
- `absl` flags kept in the scripts, but with clearer help text and a
  `--use_wandb` switch instead of an unconditional `wandb.init`.
- The notebook is new: the original repo had scripts only.
- `fetch_images.py` now skips files that already exist and documents
  the rate-limit behaviour up front.
- No other model or loss change: filters, margin, split, and defaults
  are faithful to the original.
