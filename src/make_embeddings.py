# Copyright 2022 Hector Yee, Bryan Bischoff
# Copyright 2026 Ali Zamani (cleaned, modernized re-implementation)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate scene and product embedding files from a trained model.

Usage:
    python3 -m src.make_embeddings \\
        --input_file=data/STL-Dataset/fashion.json --image_dir=images/ \\
        --model_name=checkpoints/pinterest_stl_model.model \\
        --output_size=64 --out_dir=outputs/

Writes outputs/scene_embed.json and outputs/product_embed.json:
{image_id: [64 floats], ...}. These are the embedding database that
make_recommendations.py scores against.
"""

import json
import os

import flax
import jax
import jax.numpy as jnp
import numpy as np
import tensorflow as tf
from absl import app, flags, logging

from src import input_pipeline, models, pin_util

FLAGS = flags.FLAGS
_INPUT_FILE = flags.DEFINE_string("input_file", None, "Input json-lines file.")
_IMAGE_DIRECTORY = flags.DEFINE_string(
    "image_dir", None, "Directory containing downloaded images."
)
_OUTDIR = flags.DEFINE_string("out_dir", "outputs", "Output directory.")
_OUTPUT_SIZE = flags.DEFINE_integer("output_size", 64, "Size of embeddings.")
_MODEL_NAME = flags.DEFINE_string("model_name", None, "Trained model file.")
_BATCH_SIZE = flags.DEFINE_integer("batch_size", 8, "Batch size.")

flags.mark_flag_as_required("model_name")
flags.mark_flag_as_required("image_dir")


def _embed_all(model, state, ids, batch_size, embed_fn):
    """Embed every ID in `ids` and return {id: [floats]}."""
    ds = tf.data.Dataset.from_tensor_slices(np.array(list(ids))).map(
        input_pipeline.process_image_with_id
    )
    ds = ds.batch(batch_size, drop_remainder=True)
    result_dict = {}
    count = 0
    for image_id, image in ds.as_numpy_iterator():
        count += 1
        if count % 100 == 0:
            logging.info("Created %d embeddings", count * batch_size)
        result = embed_fn(image)
        for i in range(batch_size):
            current_id = image_id[i].decode("utf-8")
            vec = np.array(result[i])
            result_dict[current_id] = [float(vec[j]) for j in range(vec.shape[0])]
    return result_dict


def main(argv):
    """Main function."""
    del argv  # Unused.
    tf.config.set_visible_devices([], "GPU")
    tf.compat.v1.enable_eager_execution()

    scene_product = pin_util.get_valid_scene_product(
        _IMAGE_DIRECTORY.value, _INPUT_FILE.value
    )
    logging.info("Found %d valid scene product pairs.", len(scene_product))
    unique_scenes = sorted({x[0] for x in scene_product})
    unique_products = sorted({x[1] for x in scene_product})
    logging.info(
        "Found %d unique scenes, %d unique products.",
        len(unique_scenes),
        len(unique_products),
    )

    model = models.STLModel(output_size=_OUTPUT_SIZE.value)
    logging.info("Reading model %s", _MODEL_NAME.value)
    with open(_MODEL_NAME.value, "rb") as f:
        state = flax.serialization.from_bytes(model, f.read())

    @jax.jit
    def get_scene_embed(x):
        return model.apply(state["params"], x, method=models.STLModel.get_scene_embed)

    @jax.jit
    def get_product_embed(x):
        return model.apply(
            state["params"], x, method=models.STLModel.get_product_embed
        )

    # process_image_with_id expects filenames, not bare IDs: pin_util
    # stored full paths in the pairs, so strip back to the ID list the
    # pipeline can read. The pairs hold "<image_dir>/<id>.jpg".
    scene_ids = [os.path.basename(s) for s in unique_scenes]
    product_ids = [os.path.basename(p) for p in unique_products]
    # Rebuild full paths for the dataset: the tf pipeline reads files.
    scene_paths = [os.path.join(_IMAGE_DIRECTORY.value, s) for s in scene_ids]
    product_paths = [os.path.join(_IMAGE_DIRECTORY.value, p) for p in product_ids]

    os.makedirs(_OUTDIR.value, exist_ok=True)

    scene_dict = _embed_all(
        model, state, scene_paths, _BATCH_SIZE.value, get_scene_embed
    )
    # Keys in the output are image IDs (without directory / extension),
    # matching the format make_recommendations.py expects.
    scene_dict = {
        os.path.splitext(os.path.basename(k))[0]: v for k, v in scene_dict.items()
    }
    with open(os.path.join(_OUTDIR.value, "scene_embed.json"), "w") as f:
        json.dump(scene_dict, f)

    product_dict = _embed_all(
        model, state, product_paths, _BATCH_SIZE.value, get_product_embed
    )
    product_dict = {
        os.path.splitext(os.path.basename(k))[0]: v for k, v in product_dict.items()
    }
    with open(os.path.join(_OUTDIR.value, "product_embed.json"), "w") as f:
        json.dump(product_dict, f)

    logging.info(
        "Wrote %d scene and %d product embeddings to %s",
        len(scene_dict),
        len(product_dict),
        _OUTDIR.value,
    )


if __name__ == "__main__":
    app.run(main)
