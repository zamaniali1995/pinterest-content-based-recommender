# Pinterest Content-Based Recommender

### Shop the Look: "Complete the Look" with a Two-Tower Image Model

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/JAX-Flax-orange.svg)](https://github.com/google/jax)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zamaniali1995/pinterest-content-based-recommender/blob/main/notebooks/shop-the-look-content-based-recommender.ipynb)

> **In one sentence:** give the model a photo of a scene, a room or an outfit, and it recommends the products that complete the look, using only what the images look like, not who clicked what.

This repository is a clean, modernized, end-to-end re-implementation of the Pinterest **Shop the Look** example from *Building Production Recommendation Systems in Python, and JAX!* by Bryan Bischof and Hector Yee (the [ESRecsys](https://github.com/BBischof/ESRecsys) project). The dataset is the **Shop the Look (STL) dataset** from Kang et al., CVPR 2019, *Complete the Look: Scene-based Complementary Product Recommendation*.

It is built to be read, run, and shown: one notebook runs the whole pipeline, and the `src/` package holds the same pipeline as reusable scripts.

---

## What problem does this solve?

Most recommenders are **collaborative**: "people who liked X also liked Y." That works only when you have lots of user history. It fails for new users, new products, and visual taste, where the reason something matches is *how it looks*.

This is a **content-based** recommender instead: it recommends from the *content* of the items themselves, here, the pixels of the images. A floral dress goes with a scene because the model learned that their visual styles belong together, not because other shoppers bought both.

| | Collaborative filtering | This repo (content-based) |
|---|---|---|
| Needs user history? | Yes, lots of it | No |
| Works for brand-new products? | Poorly (cold start) | Yes, if there is an image |
| What it learns from | User-item interactions | Scene and product images |
| Output | Ranked items for a user | Ranked products for a scene |

---

## How it works

A **two-tower model** (also called a two-tower or dual-encoder model): two image encoders that share the same design but learn separately, one for scenes and one for products. Each encoder turns an image into a short list of numbers, an **embedding**, 64 numbers long. Products whose embeddings point in the same direction as the scene's embedding are the best matches.

```mermaid
flowchart LR
    Scene[Scene image<br/>512 x 512 x 3] --> SceneCNN[Scene CNN tower]
    Product[Product image<br/>512 x 512 x 3] --> ProductCNN[Product CNN tower]
    SceneCNN --> SceneEmb[Scene embedding<br/>64 numbers]
    ProductCNN --> ProductEmb[Product embedding<br/>64 numbers]
    SceneEmb --> Score[Dot product = match score]
    ProductEmb --> Score
    Score --> TopK[Top 10 products]
```

**Training, in plain English:** for each scene, the model sees one product that truly appears in it (the *positive*) and several products that do not (the *negatives*). A **triplet loss** pushes the score of the positive up and the scores of the negatives down, with a margin of 1.0, so a positive must beat a negative by at least that much. A small **regularization** term keeps the embeddings near the unit sphere (length close to 1), so scores stay comparable.

Each CNN tower is a small residual network: four blocks with 16, 32, 64, then 128 filters, 3x3 convolutions with stride 2, batch normalization, Swish activation, 1x1 convolutions, a residual shortcut, and average pooling, followed by global mean pooling and a dense layer to 64 dimensions.

---

## What is inside

```
pinterest-content-based-recommender/
├── notebooks/
│   └── shop-the-look-content-based-recommender.ipynb   # the whole pipeline, start here
├── src/
│   ├── models.py                # twin-CNN STLModel (scene + product towers)
│   ├── input_pipeline.py        # tf.data image loading: 512x512, normalize to [-0.5, 0.5]
│   ├── pin_util.py              # Pinterest image URLs, scene-product pairs
│   ├── fetch_images.py          # download images, with sleep and retry
│   ├── train_shop_the_look.py   # triplet training, Adam, checkpoints
│   ├── make_embeddings.py       # embed every scene and product, save as JSON
│   ├── make_recommendations.py  # top-k dot-product retrieval, HTML output
│   └── random_item_recommender.py  # random baseline
├── data/
│   ├── STL-Dataset/README.md    # where the full dataset lives, and how to get it
│   └── sample_fashion.json      # 20 real sample records, for a smoke test
├── docs/
│   └── ARCHITECTURE.md          # two-tower design, triplet loss, serving
├── CITATION.md
├── requirements.txt
├── LICENSE                      # Apache 2.0
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/zamaniali1995/pinterest-content-based-recommender.git
cd pinterest-content-based-recommender

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Option A: the notebook (recommended)

Open `notebooks/shop-the-look-content-based-recommender.ipynb` in Jupyter or Colab and run it top to bottom. It has a **fast demo mode** (a small subset, a few hundred steps, CPU-friendly) and a **full mode** flag for the real run.

### Option B: the scripts

```bash
# 1. Get the data (see data/STL-Dataset/README.md)
# Fastest way to get the images: the authors' pre-fetched
# Weights & Biases artifact (needs the wandb CLI and a W&B login).
# The images land in ./artifacts/shop_the_look:v1, then use
# --image_dir=./artifacts/shop_the_look:v1 for training below.
wandb artifact get building-recsys/recsys-pinterest/shop_the_look:latest

# Or download the images from Pinterest yourself instead:
python3 -m src.fetch_images --input_file=data/STL-Dataset/fashion.json \
    --output_dir=images/ --max_lines=100000 --sleep_time=5

# 2. Sanity check: the random baseline
python3 -m src.random_item_recommender \
    --input_file=data/STL-Dataset/fashion-cat.json --output_html=outputs/random.html

# 3. Train (full run: 30,000 steps, lr 1e-4, regularization 0.2, embedding size 64)
python3 -m src.train_shop_the_look --input_file=data/STL-Dataset/fashion.json \
    --image_dir=images/ --max_steps=30000 --learning_rate=0.0001 \
    --regularization=0.2 --output_size=64 --model_name=pinterest_stl_model

# 4. Build the embedding database
python3 -m src.make_embeddings --input_file=data/STL-Dataset/fashion.json \
    --image_dir=images/ --model_name=checkpoints/pinterest_stl.model --output_size=64

# 5. Recommend
python3 -m src.make_recommendations \
    --product_embed=outputs/product_embed.json \
    --scene_embed=outputs/scene_embed.json
```

Weights & Biases logging is **optional and off by default**. Pass `--use_wandb` to training if you have an account and want experiment tracking; the notebook never requires it.

---

## The dataset

**Shop the Look (STL)**, from the [STL-Dataset repository](https://github.com/kang205/STL-Dataset) and the paper below. Each line of `fashion.json` is one scene-product pair:

```json
{"product": "0027e30879ce3d87f82f699f148bff7e",
 "scene": "cdab9160072dd1800038227960ff6467",
 "bbox": [0.434097, 0.859363, 0.560254, 1.0]}
```

- `product` / `scene`: 32-character hex IDs. The image URL is `http://i.pinimg.com/400x/<id[0:2]>/<id[2:4]>/<id[4:6]>/<id>.jpg`.
- `bbox`: `[left, top, right, bottom]`, normalized coordinates of where the product appears in the scene.
- `fashion-cat.json` maps product IDs to categories.

The full files (`fashion.json` ~9.8 MB, `home.json` ~13 MB) are **not** committed here; download them as described in `data/STL-Dataset/README.md`. A 20-record sample is in `data/sample_fashion.json`.

Full citation: see [CITATION.md](CITATION.md).

---

## Results

The notebook reports **Recall@10**: for a held-out scene, is the true product among the model's top 10 recommendations? Random guessing scores near `10 / number of products`, essentially zero on a large catalog. The trained model should beat random by a wide margin; the exact number depends on the subset and steps you run, so the notebook prints both numbers side by side rather than claiming a fixed score.

| Method | Recall@10 (held-out scenes) |
|---|---|
| Random baseline | ~0 (10 / catalog size) |
| Two-tower CNN, fast demo mode | printed by the notebook |
| Two-tower CNN, full 30k-step run | printed by the notebook |

Sample recommendations (scene on the left, top products ranked below it) are saved as HTML in `outputs/` by `make_recommendations.py` and shown inline in the notebook.

---

## Limitations, honestly

- **Old stack, modernized with care.** The 2022 original pinned Python 3.9, TensorFlow 2.9, and JAX 0.3.25. This repo moves to Python 3.11+ and current JAX/Flax/Optax. The model math is unchanged; dependency versions are the main thing that moved.
- **Image downloading is slow and rate-limited.** Pinterest may throttle bulk downloads. `fetch_images.py` sleeps between requests and retries with a growing backoff, but fetching the full set still takes a long time. Start with the sample or a small `--max_lines`.
- **Random negatives are easy negatives.** Training samples negatives uniformly at random, so most are obviously wrong. Hard-negative mining would likely improve ranking quality.
- **No text, no user signal.** The model sees pixels only. Category, title, and user taste are all unused, by design, for this content-based study.
- **Small CNN, not a pretrained backbone.** The towers are trained from scratch. A pretrained vision backbone would almost certainly do better, and is listed in the roadmap.

## Roadmap

- [ ] Hard-negative mining and in-batch negatives
- [ ] Pretrained backbone (e.g. a frozen vision encoder) as the tower
- [ ] Category and text features alongside the image
- [ ] Approximate nearest-neighbour index (e.g. FAISS/ScaNN) for serving at scale
- [ ] A small FastAPI serving demo: embed a scene, return top-k products

---

## Credits

- Original code and book: Bryan Bischof and Hector Yee, *Building Production Recommendation Systems in Python, and JAX!* ([ESRecsys](https://github.com/BBischof/ESRecsys)), Apache 2.0. This repo is a cleaned, modernized re-implementation inspired by that work; the original authors' copyright is preserved in the file headers.
- Dataset and paper: Wang-Cheng Kang, Eric Kim, Jure Leskovec, Charles Rosenberg, and Julian McAuley (2019), *Complete the Look: Scene-based Complementary Product Recommendation*, CVPR 2019.
- Adaptation and notebook: Ali Zamani ([@zamaniali1995](https://github.com/zamaniali1995)).

License: Apache License 2.0, see [LICENSE](LICENSE).
