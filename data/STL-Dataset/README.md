# Shop the Look dataset

The full dataset files are **not** committed to this repository (they are
large, and the images are downloaded separately). Get them from the
original source:

- Repository: https://github.com/kang205/STL-Dataset
- Paper: Kang et al. (2019), *Complete the Look: Scene-based Complementary
  Product Recommendation*, CVPR 2019 (see `CITATION.md` in the repo root).

## Files to download into this directory

| File | Size | Contents |
|---|---|---|
| `fashion.json` | ~9.8 MB | Scene-product pairs, fashion |
| `fashion-cat.json` | ~2.9 MB | Product ID to category, fashion |
| `home.json` | ~13 MB | Scene-product pairs, home |
| `home-cat.json` | ~2.9 MB | Product ID to category, home |

Download them with:

```bash
cd data/STL-Dataset
curl -L -o fashion.json https://raw.githubusercontent.com/kang205/STL-Dataset/master/fashion.json
curl -L -o fashion-cat.json https://raw.githubusercontent.com/kang205/STL-Dataset/master/fashion-cat.json
# home.json / home-cat.json the same way, if you want the home split
```

(If the raw URLs move, download the files from the repository page
linked above and place them here.)

## Record format

Each line of `fashion.json` / `home.json` is one JSON object:

```json
{"product": "0027e30879ce3d87f82f699f148bff7e",
 "scene": "cdab9160072dd1800038227960ff6467",
 "bbox": [0.434097, 0.859363, 0.560254, 1.0]}
```

- `product` / `scene`: 32-character hex image IDs. The image URL is
  `http://i.pinimg.com/400x/<id[0:2]>/<id[2:4]>/<id[4:6]>/<id>.jpg`
  (see `src/pin_util.py`, `key_to_url`).
- `bbox`: `[left, top, right, bottom]`, normalized coordinates of the
  box where the product appears inside the scene image. Top-left is
  (0, 0). This repo does not use the bounding box for training; it is
  kept for reference and for drawing boxes on scenes.

`fashion-cat.json` is a single JSON object mapping product IDs to
category names, for example `"0027e30879ce3d87f82f699f148bff7e": "dresses"`.

## Images

Images are **not** in the dataset files, only IDs. There are two ways
to get them.

### Option 1: download the pre-fetched images from Weights & Biases (fastest)

The authors uploaded the already-downloaded images as a Weights &
Biases artifact. This is the shortcut from the original ESRecsys
instructions, and it skips the slow Pinterest scrape entirely:

```bash
wandb artifact get building-recsys/recsys-pinterest/shop_the_look:latest
```

The images land in `./artifacts/shop_the_look:v1`. Use that directory
as the image directory for training and embeddings, for example
`--image_dir=./artifacts/shop_the_look:v1`. This needs the `wandb`
CLI (`pip install wandb`) and a Weights & Biases account / login
(`wandb login`).

### Option 2: download the images from Pinterest yourself

```bash
python3 -m src.fetch_images --input_file=data/STL-Dataset/fashion.json \
    --output_dir=images/ --max_lines=100000 --sleep_time=5
```

This takes a long time for the full set and Pinterest may rate-limit
bulk downloads, so the script sleeps between requests and retries with
a growing backoff. Start small (`--max_lines=1000`) for a first run.
Downloaded images are git-ignored.

## Sample

`data/sample_fashion.json` holds 20 real records from the start of
`fashion.json`, so the notebook and the data-loading code can be smoke
tested without downloading anything.
