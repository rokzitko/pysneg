# SPDX-License-Identifier: GPL-2.0-or-later
"""Sphinx configuration of the pysneg documentation.

Build with ``python -m sphinx -b html docs docs/_build/html``.
"""

import pysneg

project = "pysneg"
author = "Rok Žitko"
copyright = "Rok Žitko"
release = version = pysneg.__version__

extensions = [
    "myst_parser",              # the pages are written in Markdown
    "sphinx.ext.autodoc",       # API reference from the docstrings
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

# Markdown: $...$ and $$...$$ for mathematics, as rendered by GitHub, and
# heading anchors with the same names as on GitHub.
myst_enable_extensions = ["dollarmath", "amsmath"]
myst_heading_anchors = 3

autodoc_member_order = "bysource"
add_module_names = False

exclude_patterns = ["_build"]
html_theme = "furo"
html_title = f"pysneg {release}"
