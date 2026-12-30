# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#

"""Sphinx documentation builder configuration."""

import os
import re
import sys

sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.abspath('../../'))

from setuptools_scm import get_version

# -- Project information -----------------------------------------------------

project = 'pyiqa'
copyright = '2021 - 2026, Chaofeng Chen'
author = 'Chaofeng Chen'

# The full version, including alpha/beta/rc tags
release = get_version(
    root=os.path.abspath(os.path.join(os.path.dirname(__file__), '..')),
    version_scheme='post-release',
    local_scheme='no-local-version',
    fallback_version='0.0.0',
)
version = '.'.join(release.split('.')[:2])


# -- General configuration ---------------------------------------------------

# Markdown support
from recommonmark.parser import CommonMarkParser

source_parsers = {
    '.md': CommonMarkParser,
}

source_suffix = ['.rst', '.md']

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.doctest',
    'sphinx.ext.intersphinx',
    'sphinx.ext.todo',
    'sphinx.ext.coverage',
    'sphinx.ext.mathjax',
    'sphinx.ext.ifconfig',
    'sphinx.ext.viewcode',
    'sphinx.ext.githubpages',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'recommonmark',
    'sphinx_markdown_tables',
    'autoapi.extension',
]

# Config autoapi
autoapi_dirs = ['../pyiqa/']
autoapi_type = 'python'
autoapi_add_toctree_entry = False

autoapi_options = [
    'members',
    'undoc-members',
    'show-inheritance',
]
autodoc_typehints = 'signature'

def format_docstring(app, what, name, obj, options, lines):
    """Keep paper citations and Google-style sections separate from prose."""
    formatted = []
    block_end = None
    for line in lines:
        if block_end:
            if line.strip() == block_end:
                if block_end == '}':
                    formatted.append('    ' + line)
                formatted.append('')
                block_end = None
            else:
                formatted.append('    ' + line)
            continue
        if re.match(r'^@\w+\{', line):
            formatted.extend(['', '.. code-block:: bibtex', '', '    ' + line])
            block_end = '}'
            continue
        if line.strip() == '```python':
            formatted.extend(['', '.. code-block:: python', ''])
            block_end = '```'
            continue
        section = line in ('Args:', 'Returns:', 'Raises:', 'Reference:', 'Refer to:')
        starts_list = re.match(r'^ +(- |1\. )', line) and not (
            formatted and formatted[-1].lstrip().startswith('- ')
        )
        if (section or starts_list) and formatted and formatted[-1]:
            formatted.append('')
        formatted.append(line)
    lines[:] = formatted


def skip_attributes(app, what, name, obj, skip, options):
    """Skip attribute members while documenting API objects in Sphinx.

    Args:
        app: Sphinx application instance.
        what: Type of the documented object.
        name: Fully qualified name of the object.
        obj: Object being documented.
        skip: Current skip decision.
        options: AutoAPI options for the object.

    Returns:
        bool or None: ``True`` to skip attributes, otherwise ``None`` to use
        the default behavior.
    """
    if what == 'attribute':
        return True  # Skip all attributes
    return None  # Use default behavior for other members


def setup(sphinx):
    """Register custom Sphinx docstring event handlers.

    Args:
        sphinx: Sphinx application instance used to connect event handlers.
    """
    sphinx.connect('autoapi-skip-member', skip_attributes)
    # Run before Napoleon converts sections into reStructuredText fields.
    sphinx.connect('autodoc-process-docstring', format_docstring, priority=400)


# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['build', '_build']


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# html_theme = 'alabaster'
# html_theme = 'sphinx_rtd_theme'
html_theme = 'furo'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []
