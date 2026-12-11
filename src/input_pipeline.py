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

"""Image loading and preprocessing for Shop the Look.

Every image is decoded as JPEG, resized/cropped to 512x512, and
normalized to [-0.5, 0.5] (pixel / 255, minus 0.5). Triplets are
(scene, positive product, negative product) filename triples.
"""

from typing import Sequence, Tuple

import tensorflow as tf


def normalize_image(img):
    """Scale pixels from [0, 255] to [-0.5, 0.5]."""
    img = tf.cast(img, dtype=tf.float32)
    img = (img / 255.0) - 0.5
    return img


def process_image(x):
    """Read one image file and return a 512x512x3 normalized tensor."""
    x = tf.io.read_file(x)
    x = tf.io.decode_jpeg(x, channels=3)
    x = tf.image.resize_with_crop_or_pad(x, 512, 512)
    x = normalize_image(x)
    return x


def process_image_with_id(image_id):
    """Return (id, image) so embeddings can be matched back to IDs."""
    image = process_image(image_id)
    return image_id, image


def process_triplet(x):
    """Process a (scene, positive, negative) filename triplet."""
    return (process_image(x[0]), process_image(x[1]), process_image(x[2]))


def create_dataset(triplet: Sequence[Tuple[str, str, str]]):
    """Build a tf.data.Dataset of processed triplets.

    Args:
        triplet: Filenames of (scene, positive product, negative product).
    """
    ds = tf.data.Dataset.from_tensor_slices(triplet)
    ds = ds.map(process_triplet)
    return ds
