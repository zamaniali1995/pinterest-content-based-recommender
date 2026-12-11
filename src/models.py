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
#
# NOTE (2026 adaptation): the architecture, filter sizes, and scoring are
# faithful to the original ESRecsys Pinterest model. Only the surrounding
# code (type hints, docstrings, Flax API usage) was cleaned up for
# current Flax/JAX versions.

"""Two-tower image model for Shop the Look content recommendation.

One tower encodes the scene image, the other encodes the product image.
Each tower outputs an embedding; the match score between a scene and a
product is the dot product of their embeddings. See docs/ARCHITECTURE.md.
"""

from typing import Sequence

import jax.numpy as jnp
from flax import linen as nn


class CNN(nn.Module):
    """Small residual CNN that maps an image to an embedding.

    Attributes:
        filters: Number of filters in each residual block, e.g. [16, 32, 64, 128].
        output_size: Dimension of the output embedding.
    """

    filters: Sequence[int]
    output_size: int

    @nn.compact
    def __call__(self, x, train: bool = True):
        for num_filters in self.filters:
            # Stride 2 downsamples 2x.
            residual = nn.Conv(num_filters, (3, 3), (2, 2))(x)
            x = nn.Conv(num_filters, (3, 3), (2, 2))(x)
            x = nn.BatchNorm(use_running_average=not train, use_bias=False)(x)
            x = nn.swish(x)
            x = nn.Conv(num_filters, (1, 1), (1, 1))(x)
            x = nn.BatchNorm(use_running_average=not train, use_bias=False)(x)
            x = nn.swish(x)
            x = nn.Conv(num_filters, (1, 1), (1, 1))(x)
            x = nn.BatchNorm(use_running_average=not train, use_bias=False)(x)
            x = x + residual
            # Average pool downsamples 2x.
            x = nn.avg_pool(x, (3, 3), strides=(2, 2), padding="SAME")
        # Global mean pool over height and width, then project to the
        # embedding size.
        x = jnp.mean(x, axis=(1, 2))
        x = nn.Dense(self.output_size, dtype=jnp.float32)(x)
        return x


class STLModel(nn.Module):
    """Shop the Look model: scores a (scene, product) pair.

    Two separate CNN towers share an architecture but not weights.
    The score is the dot product of the scene and product embeddings.

    Attributes:
        output_size: Dimension of the scene/product embeddings (64 in the
            full run).
    """

    output_size: int

    def setup(self):
        default_filters = [16, 32, 64, 128]
        self.scene_cnn = CNN(filters=default_filters, output_size=self.output_size)
        self.product_cnn = CNN(filters=default_filters, output_size=self.output_size)

    def get_scene_embed(self, scene):
        """Embed a batch of scene images (inference mode: no BatchNorm updates)."""
        return self.scene_cnn(scene, False)

    def get_product_embed(self, product):
        """Embed a batch of product images (inference mode)."""
        return self.product_cnn(product, False)

    def __call__(self, scene, pos_product, neg_product, train: bool = True):
        """Score a positive and a negative product against a scene.

        Returns:
            (pos_score, neg_score, scene_embed, pos_product_embed,
             neg_product_embed). Scores are dot products of embeddings.
        """
        scene_embed = self.scene_cnn(scene, train)

        pos_product_embed = self.product_cnn(pos_product, train)
        pos_score = jnp.sum(scene_embed * pos_product_embed, axis=-1)

        neg_product_embed = self.product_cnn(neg_product, train)
        neg_score = jnp.sum(scene_embed * neg_product_embed, axis=-1)

        return pos_score, neg_score, scene_embed, pos_product_embed, neg_product_embed
