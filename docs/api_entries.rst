Python API
==========

Use ``pyiqa.list_models`` to filter metrics, ``pyiqa.get_metric_info`` to
inspect their defaults and ``pyiqa.create_metric`` to instantiate one.
See :doc:`examples` for working code and :doc:`Dataset_Preparation` for
``pyiqa.get_dataset_info`` and ``pyiqa.load_dataset``.

Choose the right arguments
--------------------------

Check ``pyiqa.get_metric_info(name)['input_type']`` before loading weights.
The resulting metric also exposes ``metric.input_type``. Use this field to
choose arguments, since the FR/NR label alone cannot distinguish a folder
from an image or tell you whether captions are required.

.. list-table::
   :header-rows: 1
   :widths: 20 42 38

   * - Input type
     - Call
     - Example result
   * - ``image``
     - ``metric(target)``
     - MUSIQ scores per image
   * - ``image_pair``
     - ``metric(target, reference)``
     - PSNR in dB per pair
   * - ``image_text``
     - ``metric(target, caption_list=captions)``
     - CLIPScore per image and caption
   * - ``comparison``
     - ``metric(first, second)``
     - FGResQ scores, rank and rank probability
   * - ``folder``
     - ``metric(directory)``
     - Inception Score mean and standard deviation
   * - ``folder_pair``
     - ``metric(generated, originals)``
     - One FID distance for the collections

For image inputs, use paths or batched tensors. For ``image_text``, supply
one caption per image. FID also accepts ``dataset_name`` and ``dataset_res``
in place of a reference directory when precomputed statistics are available.

Reference
---------

.. toctree::
   :maxdepth: 4

   autoapi/pyiqa/api_helpers/index
   autoapi/pyiqa/metric_info/index
   autoapi/pyiqa/default_model_configs/index
   autoapi/pyiqa/data/dataset_api/index
