API entries 
============

Common metric options such as ``as_loss``, ``device``, and input-range checking
are documented on ``InferenceModel``. Metric-specific initialization options,
including ``test_y_channel`` and ``crop_border`` for PSNR, are available from the
architecture modules.

.. toctree::
   :maxdepth: 4
   
   autoapi/pyiqa/api_helpers/index
   autoapi/pyiqa/default_model_configs/index
   autoapi/pyiqa/models/inference_model/index
   autoapi/pyiqa/archs/index
