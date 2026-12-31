Installation
=================

Requirements
------------
- Python 3.10 or later (required by ``transformers>=5.0``).
- PyTorch and torchvision must be compatible with each other. Install a build
  appropriate for your CPU/CUDA setup using the
  `official PyTorch instructions <https://pytorch.org/get-started/locally/>`_.
- A CUDA-enabled PyTorch installation and a supported NVIDIA GPU are required
  for CUDA inference. CPU inference is also supported.
- Some optional metrics have additional model-specific dependencies or minimum
  library versions. See the corresponding model card.

Install with pip
----------------
::

    pip install pyiqa

The default installation includes all metrics, dataset evaluation and pytest.
Model weights download as needed. For training, add TensorBoard and Weights &
Biases with::

    pip install "pyiqa[train]"

Verify the installation
-----------------------

Run these commands in the same environment where you installed PyIQA.

.. code-block:: bash

    python -c "import pyiqa; print(pyiqa.create_metric('psnr', device='cpu').lower_better)"
    pyiqa -ls

The first command prints ``False`` because higher PSNR is better. The
second lists the installed metrics. If the shell cannot find ``pyiqa``,
try ``python -m pyiqa.pyiqa_cmd -ls``. See :doc:`examples` for a CPU
calculation that requires no downloads.

These docs track the repository. If your release lacks an option such as
``--info``, install the latest source using either method below.

Install the latest GitHub version
---------------------------------
::

    pip install git+https://github.com/chaofengc/IQA-PyTorch.git

Install a local checkout
------------------------
::

    git clone https://github.com/chaofengc/IQA-PyTorch.git
    cd IQA-PyTorch
    pip install -e .

For training from a checkout use::

    pip install -e ".[train]"

For development tools (``ruff``, ``yapf``, ``pre-commit``), install the ``dev`` extra::

    pip install -e ".[dev]"

The editable install includes the ``pyiqa`` and ``pyiqa-gmad`` command-line
entry points. To build a wheel and source distribution from a checkout, install
the ``build`` package and run ``python -m build`` from the repository root.

To work on training and development together, run ``pip install -e ".[train,dev]"``.
The scripts, example configurations and sample images in these guides use
paths relative to the checkout root.
