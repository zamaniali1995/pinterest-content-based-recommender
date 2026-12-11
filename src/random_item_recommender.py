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

"""Random baseline recommender.

Picks products at random from the catalog and writes them as an HTML
table. Every learned model in this repo must beat this baseline; if it
does not, the model has learned nothing.

Usage:
    python3 -m src.random_item_recommender \\
        --input_file=data/STL-Dataset/fashion-cat.json \\
        --output_html=outputs/random.html
"""

import json
import random
from typing import Dict

from absl import app, flags

from src import pin_util

FLAGS = flags.FLAGS
_INPUT_FILE = flags.DEFINE_string("input_file", None, "Input catalog json file.")
_OUTPUT_HTML = flags.DEFINE_string("output_html", None, "The output html file.")
_NUM_ITEMS = flags.DEFINE_integer(
    "num_items", 10, "Number of items to recommend."
)

flags.mark_flag_as_required("input_file")
flags.mark_flag_as_required("output_html")


def read_catalog(catalog: str) -> Dict[str, str]:
    """Read a product-ID to category catalog."""
    with open(catalog, "r") as f:
        return json.loads(f.read())


def dump_html(subset, output_html: str) -> None:
    """Write a subset of (product ID, category) pairs as an HTML table."""
    with open(output_html, "w") as f:
        f.write("<HTML>\n")
        f.write(
            "<TABLE><tr><th>Key</th><th>Category</th><th>Image</th></tr>"
        )
        for key, category in subset:
            img_url = '<img src="%s">' % pin_util.key_to_url(key)
            f.write(
                "<tr><td>%s</td><td>%s</td><td>%s</td></tr>\n"
                % (key, category, img_url)
            )
        f.write("</TABLE></HTML>")


def main(argv):
    """Main function."""
    del argv  # Unused.
    catalog = read_catalog(_INPUT_FILE.value)
    catalog = list(catalog.items())
    random.shuffle(catalog)
    dump_html(catalog[: _NUM_ITEMS.value], _OUTPUT_HTML.value)


if __name__ == "__main__":
    app.run(main)
