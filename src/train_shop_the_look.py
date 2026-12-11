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
# NOTE (2026 adaptation): Weights & Biases is now optional and off by
# default (pass --use_wandb to enable it). Everything else, the triplet
# generation, the 90/10 split, the triplet loss with margin 1.0 and the
# norm regularization, is faithful to the original.

"""Train the Shop the Look two-tower model.

Usage (full run):
    python3 -m src.train_shop_the_look \\
        --input_file=data/STL-Dataset/fashion.json --image_dir=images/ \\
        --max_steps=30000 --learning_rate=0.0001 --regularization=0.2 \\
        --output_size=64 --checkpoint_every_steps=10000 \\
        --model_name=pinterest_stl_model

For a quick smoke test, use --max_steps=200 --max_pairs=2000.
"""

import os
from typing import Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorflow as tf
from absl import app, flags, logging
from flax import linen as nn, serialization
from flax.training import checkpoints, train_state

from src import input_pipeline, models, pin_util

FLAGS = flags.FLAGS
_INPUT_FILE = flags.DEFINE_string(
    "input_file", "data/STL-Dataset/fashion.json", "Input json-lines file."
)
_IMAGE_DIRECTORY = flags.DEFINE_string(
    "image_dir", "images/", "Directory with the downloaded images."
)
_NUM_NEG = flags.DEFINE_integer("num_neg", 5, "How many negatives per positive.")
_LEARNING_RATE = flags.DEFINE_float("learning_rate", 1e-3, "Learning rate.")
_REGULARIZATION = flags.DEFINE_float(
    "regularization", 0.1, "Weight of the embedding-norm regularization."
)
_OUTPUT_SIZE = flags.DEFINE_integer(
    "output_size", 32, "Size of output embedding."
)
_BATCH_SIZE = flags.DEFINE_integer("batch_size", 16, "Batch size.")
_LOG_EVERY_STEPS = flags.DEFINE_integer(
    "log_every_steps", 100, "Log every this many steps."
)
_EVAL_EVERY_STEPS = flags.DEFINE_integer(
    "eval_every_steps", 2000, "Evaluate every this many steps."
)
_CHECKPOINT_EVERY_STEPS = flags.DEFINE_integer(
    "checkpoint_every_steps", 100000, "Checkpoint every this many steps."
)
_MAX_STEPS = flags.DEFINE_integer("max_steps", 30000, "Max number of steps.")
_MAX_PAIRS = flags.DEFINE_integer(
    "max_pairs", 0, "If > 0, use only the first N scene-product pairs (smoke test)."
)
_WORKDIR = flags.DEFINE_string(
    "work_dir", "checkpoints", "Work directory for checkpoints."
)
_MODEL_NAME = flags.DEFINE_string(
    "model_name", "pinterest_stl_model", "Model name for the saved artifact."
)
_RESTORE_CHECKPOINT = flags.DEFINE_bool(
    "restore_checkpoint", False, "If true, restore from the latest checkpoint."
)
_USE_WANDB = flags.DEFINE_bool(
    "use_wandb", False, "If true, log to Weights & Biases (needs an account)."
)


def generate_triplets(
    scene_product: Sequence[Tuple[str, str]], num_neg: int
) -> Tuple[Sequence[Tuple[str, str, str]], Sequence[Tuple[str, str, str]]]:
    """Build (scene, positive, negative) triplets, 90% train / 10% test.

    Every 10th pair goes to the test set. Negatives are products sampled
    uniformly at random from other pairs.
    """
    count = len(scene_product)
    train, test = [], []
    key = jax.random.PRNGKey(0)
    for i in range(count):
        scene, pos = scene_product[i]
        is_test = i % 10 == 0
        key, subkey = jax.random.split(key)
        neg_indices = jax.random.randint(subkey, [num_neg], 0, count - 1)
        for neg_idx in neg_indices:
            _, neg = scene_product[int(neg_idx)]
            if is_test:
                test.append((scene, pos, neg))
            else:
                train.append((scene, pos, neg))
    return train, test


def _triplet_loss(result, regularization: float) -> jnp.ndarray:
    """Margin-1 triplet loss plus embedding-norm regularization."""
    pos_score, neg_score = result[0], result[1]
    triplet_loss = jnp.sum(nn.relu(1.0 + neg_score - pos_score))

    def reg_fn(embed):
        return nn.relu(jnp.sqrt(jnp.sum(jnp.square(embed), axis=-1)) - 1.0)

    reg_loss = reg_fn(result[2]) + reg_fn(result[3]) + reg_fn(result[4])
    return triplet_loss + regularization * jnp.sum(reg_loss)


def train_step(state, scene, pos_product, neg_product, regularization, batch_size):
    """One Adam step on a batch of triplets."""

    def loss_fn(params):
        result, _ = state.apply_fn(
            params, scene, pos_product, neg_product, True, mutable=["batch_stats"]
        )
        return _triplet_loss(result, regularization) / batch_size

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    return state.apply_gradients(grads=grads), loss


def eval_step(state, scene, pos_product, neg_product):
    """Triplet loss on a batch, without the regularization term."""

    def loss_fn(params):
        result, _ = state.apply_fn(
            state.params, scene, pos_product, neg_product, True, mutable=["batch_stats"]
        )
        return jnp.sum(nn.relu(1.0 + result[1] - result[0]))

    return loss_fn(state.params)


def shuffle_array(key, x):
    """Deterministic shuffle of a list using a JAX PRNG key."""
    num = len(x)
    to_swap = jax.random.randint(key, [num], 0, num - 1)
    return [x[int(t)] for t in to_swap]


def main(argv):
    """Main function."""
    del argv  # Unused.

    run = None
    if _USE_WANDB.value:
        import wandb

        run = wandb.init(
            config={
                "learning_rate": _LEARNING_RATE.value,
                "regularization": _REGULARIZATION.value,
                "output_size": _OUTPUT_SIZE.value,
            },
            project="recsys-pinterest",
        )

    tf.config.set_visible_devices([], "GPU")
    tf.compat.v1.enable_eager_execution()
    logging.info(
        "Image dir %s, input file %s", _IMAGE_DIRECTORY.value, _INPUT_FILE.value
    )
    scene_product = pin_util.get_valid_scene_product(
        _IMAGE_DIRECTORY.value, _INPUT_FILE.value
    )
    if _MAX_PAIRS.value > 0:
        scene_product = scene_product[: _MAX_PAIRS.value]
    logging.info("Found %d valid scene product pairs.", len(scene_product))
    if not scene_product:
        raise ValueError(
            "No valid scene-product pairs found. Download images first: "
            "python3 -m src.fetch_images --input_file=%s --output_dir=%s"
            % (_INPUT_FILE.value, _IMAGE_DIRECTORY.value)
        )

    train, test = generate_triplets(scene_product, _NUM_NEG.value)
    logging.info("Train triplets %d, test triplets %d", len(train), len(test))

    key = jax.random.PRNGKey(0)
    train = shuffle_array(key, train)
    test = shuffle_array(key, test)
    train = np.array(train)
    test = np.array(test)

    train_ds = input_pipeline.create_dataset(train).repeat()
    train_ds = train_ds.batch(_BATCH_SIZE.value).prefetch(tf.data.AUTOTUNE)
    test_ds = input_pipeline.create_dataset(test).repeat()
    test_ds = test_ds.batch(_BATCH_SIZE.value)

    stl = models.STLModel(output_size=_OUTPUT_SIZE.value)
    train_it = train_ds.as_numpy_iterator()
    test_it = test_ds.as_numpy_iterator()
    x = next(train_it)
    key, subkey = jax.random.split(key)
    params = stl.init(subkey, x[0], x[1], x[2])
    tx = optax.adam(learning_rate=_LEARNING_RATE.value)
    state = train_state.TrainState.create(apply_fn=stl.apply, params=params, tx=tx)
    if _RESTORE_CHECKPOINT.value:
        state = checkpoints.restore_checkpoint(_WORKDIR.value, state)

    train_step_fn = jax.jit(train_step)
    eval_step_fn = jax.jit(eval_step)

    losses = []
    init_step = int(state.step)
    logging.info("Starting at step %d", init_step)
    regularization = _REGULARIZATION.value
    batch_size = _BATCH_SIZE.value
    eval_steps = max(1, int(len(test) / batch_size))
    for i in range(init_step, _MAX_STEPS.value + 1):
        batch = next(train_it)
        state, loss = train_step_fn(
            state, batch[0], batch[1], batch[2], regularization, batch_size
        )
        losses.append(loss)
        if i % _CHECKPOINT_EVERY_STEPS.value == 0 and i > 0:
            logging.info("Saving checkpoint")
            checkpoints.save_checkpoint(_WORKDIR.value, state, state.step, keep=3)
        metrics = {"step": int(state.step)}
        if i % _EVAL_EVERY_STEPS.value == 0 and i > 0:
            eval_loss = []
            for _ in range(eval_steps):
                ebatch = next(test_it)
                eval_loss.append(
                    eval_step_fn(state, ebatch[0], ebatch[1], ebatch[2])
                )
            metrics["eval_loss"] = float(jnp.mean(jnp.array(eval_loss)) / batch_size)
        if i % _LOG_EVERY_STEPS.value == 0 and i > 0:
            metrics["train_loss"] = float(jnp.mean(jnp.array(losses)))
            losses = []
            if run is not None:
                run.log(metrics)
            logging.info(metrics)

    logging.info("Saving as %s", _MODEL_NAME.value)
    os.makedirs(_WORKDIR.value, exist_ok=True)
    data = serialization.to_bytes(state)
    with open(
        os.path.join(_WORKDIR.value, _MODEL_NAME.value + ".model"), "wb"
    ) as f:
        f.write(data)
    if run is not None:
        import wandb

        artifact = wandb.Artifact(
            name=_MODEL_NAME.value,
            metadata={"output_size": _OUTPUT_SIZE.value},
            type="model",
        )
        with artifact.new_file("pinterest_stl.model", "wb") as f:
            f.write(data)
        run.log_artifact(artifact)


if __name__ == "__main__":
    app.run(main)
