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

"""Make recommendations from precomputed scene/product embeddings.

Usage:
    python3 -m src.make_recommendations \\
        --product_embed=outputs/product_embed.json \\
        --scene_embed=outputs/scene_embed.json --output_dir=outputs/

For each scene, scores every product by dot product with the scene
embedding and writes one HTML file per scene (00000.html, ...) with
the scene image and its top-k products, ranked, with scores.
"""

import json
import os
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import tensorflow as tf
from absl import app, flags, logging

from src import pin_util

FLAGS = flags.FLAGS
_PRODUCT_EMBED = flags.DEFINE_string(
    "product_embed", None, "Product embedding json."
)
_SCENE_EMBED = flags.DEFINE_string("scene_embed", None, "Scene embedding json.")
_TOP_K = flags.DEFINE_integer(
    "top_k", 10, "Number of top scoring products to return per scene."
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir", "outputs", "Location to write output HTML files."
)
_MAX_RESULTS = flags.DEFINE_integer(
    "max_results", 100, "Max scenes to score."
)

flags.mark_flag_as_required("product_embed")
flags.mark_flag_as_required("scene_embed")


def find_top_k(scene_embedding, product_embeddings, k):
    """Top-k products by dot product with the scene embedding.

    Args:
        scene_embedding: Embedding vector for one scene.
        product_embeddings: Embedding matrix for all products.
        k: Number of top results to return.

    Returns:
        (scores, indices) from jax.lax.top_k.
    """
    scores = jnp.sum(scene_embedding * product_embeddings, axis=-1)
    return jax.lax.top_k(scores, k)


def local_file_to_pin_url(filename):
    """Convert a local filename / image ID to a Pinterest image tag."""
    key = filename.split("/")[-1].split(".")[0]
    return '<img src="%s">' % pin_util.key_to_url(key)


def save_results(filename, scene_key, scores_and_indices, index_to_key):
    """Save one scene's top-k results as an HTML document."""
    scores, indices = scores_and_indices
    scores = np.array(scores)
    indices = np.array(indices)
    with open(filename, "w") as f:
        f.write("<HTML>\n")
        f.write("Nearest neighbors to %s<br>\n" % local_file_to_pin_url(scene_key))
        for i in range(scores.shape[0]):
            product_key = index_to_key[int(indices[i])]
            f.write(
                "Rank %d Score %f<br>%s<br>\n"
                % (i + 1, scores[i], local_file_to_pin_url(product_key))
            )
        f.write("</HTML>\n")


def main(argv):
    """Main function."""
    del argv  # Unused.
    tf.config.set_visible_devices([], "GPU")
    tf.compat.v1.enable_eager_execution()
    os.makedirs(_OUTPUT_DIR.value, exist_ok=True)

    with open(_PRODUCT_EMBED.value, "r") as f:
        product_dict = json.load(f)
    with open(_SCENE_EMBED.value, "r") as f:
        scene_dict = json.load(f)

    index_to_key: Dict[int, str] = {}
    product_embeddings = []
    for index, (key, vec) in enumerate(product_dict.items()):
        index_to_key[index] = key
        product_embeddings.append(np.array(vec))
    product_embeddings = jnp.stack(product_embeddings, axis=0)

    top_k_finder = jax.jit(find_top_k, static_argnames=["k"])

    for index, (scene_key, scene_vec) in enumerate(scene_dict.items()):
        if index > _MAX_RESULTS.value:
            break
        scene_embed = jnp.expand_dims(jnp.array(scene_vec), axis=0)
        scores_and_indices = top_k_finder(
            scene_embed, product_embeddings, _TOP_K.value
        )
        filename = os.path.join(_OUTPUT_DIR.value, "%05d.html" % index)
        save_results(filename, scene_key, scores_and_indices, index_to_key)
    logging.info("Wrote recommendations to %s", _OUTPUT_DIR.value)


if __name__ == "__main__":
    app.run(main)
