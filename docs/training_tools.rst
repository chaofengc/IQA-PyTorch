Train a model
=============

From the repository root, run ``pip install -e ".[train]"`` to add
TensorBoard and Weights & Biases. W&B logging starts only when a project
is configured.

Train DBCNN on LIVE Challenge
------------------------------

Prepare :doc:`the dataset <Dataset_Preparation>`. The supplied
``options/train/DBCNN/train_DBCNN.yml`` expects images in
``datasets/LIVEC/Images`` and labels in
``datasets/meta_info/meta_info_LIVEChallengeDataset.csv``.
Update both dataset sections if your paths differ. The configuration
requests one GPU. Set ``num_gpu: 0`` for CPU.

For one experiment, check the training and validation ``split_index``
values and run

.. code-block:: bash

   python pyiqa/train.py -opt options/train/DBCNN/train_DBCNN.yml

To repeat the experiment across the configured ``split_num`` splits,
use this command instead.

.. code-block:: bash

   python pyiqa/train_nsplits.py -opt options/train/DBCNN/train_DBCNN.yml

Check ``experiments/`` for checkpoints and logs. The multi-split script
writes its summary to ``save_final_results_path`` in the configuration.

Training API
------------

.. toctree::
   :maxdepth: 3

   autoapi/pyiqa/data/index
   autoapi/pyiqa/losses/index
   autoapi/pyiqa/models/index
   autoapi/pyiqa/train/index
   autoapi/pyiqa/train_nsplits/index
   autoapi/pyiqa/test/index
