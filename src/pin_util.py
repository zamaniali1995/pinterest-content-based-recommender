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

"""Utilities for Pinterest / Shop the Look image IDs.

Shop the Look records carry 32-character hex IDs for scenes and
products, not URLs. The image URL is built from the ID by splitting
its first six characters into three two-character path segments.
"""

import json
import os
from typing import List, Sequence, Tuple


def key_to_url(key: str) -> str:
    """Convert a Pinterest hex key into its image URL."""
    prefix = "http://i.pinimg.com/400x/%s/%s/%s/%s.jpg"
    return prefix % (key[0:2], key[2:4], key[4:6], key)


def id_to_filename(image_dir: str, image_id: str) -> str:
    """Local filename for a downloaded image ID, e.g. images/<id>.jpg."""
    return os.path.join(image_dir, image_id + ".jpg")


def is_valid_file(fname: str) -> bool:
    """True if the file exists and is non-empty."""
    return os.path.exists(fname) and os.path.getsize(fname) > 0


def get_valid_scene_product(
    image_dir: str, input_file: str
) -> Sequence[Tuple[str, str]]:
    """Read a Shop the Look JSON-lines file and return usable pairs.

    A pair is kept only when both the scene and the product image have
    been downloaded (see fetch_images.py). Pairs with a missing image
    are skipped, with no error, so a partial download still trains.

    Returns:
        List of [scene_filename, product_filename] pairs.
    """
    scene_product: List[Tuple[str, str]] = []
    with open(input_file, "r") as f:
        for line in f:
            row = json.loads(line)
            scene = id_to_filename(image_dir, row["scene"])
            product = id_to_filename(image_dir, row["product"])
            if is_valid_file(scene) and is_valid_file(product):
                scene_product.append([scene, product])
    return scene_product
