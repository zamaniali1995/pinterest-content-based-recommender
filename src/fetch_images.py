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

"""Download Shop the Look images from Pinterest.

Usage:
    python3 -m src.fetch_images --input_file=data/STL-Dataset/fashion.json \\
        --output_dir=images/ --max_lines=100000 --sleep_time=5

Warning: this takes a long time for the full dataset, and Pinterest may
rate-limit bulk downloads. The script sleeps between batches and, on a
network error, sleeps and retries with a growing backoff. Files that
already exist are skipped, so you can stop and resume safely. Start
with a small --max_lines (e.g. 1000) for a first run.
"""

import json
import os
import time
import urllib.request
from typing import FrozenSet

from absl import app
from absl import flags

from src import pin_util

FLAGS = flags.FLAGS
_INPUT_FILE = flags.DEFINE_string("input_file", None, "Input json file.")
_MAX_LINES = flags.DEFINE_integer(
    "max_lines", 100000, "Max lines to read from the input file."
)
_SLEEP_TIME = flags.DEFINE_float(
    "sleep_time", 10, "Seconds to sleep between batches of downloads."
)
_SLEEP_COUNT = flags.DEFINE_integer(
    "sleep_count", 10, "Sleep every this number of successful downloads."
)
_OUTPUT_DIR = flags.DEFINE_string("output_dir", None, "Directory to save images to.")

flags.mark_flag_as_required("input_file")
flags.mark_flag_as_required("output_dir")


def get_keys(input_file: str, max_lines: int) -> FrozenSet[str]:
    """Collect the unique scene and product IDs in the first max_lines rows."""
    keys = []
    with open(input_file, "r") as f:
        for count, line in enumerate(f):
            if count > max_lines:
                break
            row = json.loads(line)
            keys.append(row["product"])
            keys.append(row["scene"])
    return frozenset(keys)


def fetch_image(key: str, output_dir: str, sleep_time: float) -> bool:
    """Download one image. Returns True if a new file was written.

    On a network error (including rate limiting), sleeps and retries,
    adding one second to the sleep time on each retry.
    """
    output_name = os.path.join(output_dir, "%s.jpg" % key)
    if os.path.exists(output_name):
        print("%s already downloaded." % key)
        return False
    url = pin_util.key_to_url(key)
    got_something = False
    backoff = sleep_time
    while not got_something:
        try:
            with urllib.request.urlopen(url) as response:
                with open(output_name, "wb") as f:
                    f.write(response.read())
                got_something = True
        except Exception:
            print("Network error, sleeping and retrying")
            time.sleep(backoff)
            backoff = backoff + 1
    return True


def main(argv):
    """Main function."""
    del argv  # Unused.
    os.makedirs(_OUTPUT_DIR.value, exist_ok=True)

    keys = get_keys(_INPUT_FILE.value, _MAX_LINES.value)
    print("Found %d unique images to fetch" % len(keys))
    keys = sorted(keys)
    count = 0
    downloaded = 0
    for key in keys:
        count += 1
        if fetch_image(key, _OUTPUT_DIR.value, _SLEEP_TIME.value):
            downloaded += 1
            if downloaded % _SLEEP_COUNT.value == 0:
                time.sleep(_SLEEP_TIME.value)
        if count % 100 == 0:
            print("Fetched %d images of %d" % (count, len(keys)))


if __name__ == "__main__":
    app.run(main)
