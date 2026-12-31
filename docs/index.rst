PyIQA documentation
===================

Measure image quality with PyTorch. Start with :doc:`installation`, then
:doc:`compute a score on CPU <examples>` or :doc:`score a folder <cli>`.

* **Have a reference image?** Use a full-reference metric such as PSNR
  or SSIM. Check :doc:`ssim_protocol` before comparing published results.
* **Only have the target?** Choose a no-reference model such as MUSIQ.
  The :doc:`metric_reference` lists inputs and score direction.
* **Comparing generators?** Use a collection metric such as FID with
  consistent preprocessing and reference statistics.

.. toctree::
   :caption: Getting started
   :maxdepth: 1

   installation
   examples
   cli

.. toctree::
   :caption: Choosing a metric
   :maxdepth: 1

   metric_reference
   ModelCard
   ssim_protocol
   gmad

.. toctree::
   :caption: Datasets and evaluation
   :maxdepth: 1

   Dataset_Preparation
   benchmark
   training_tools

.. toctree::
   :caption: API and development
   :maxdepth: 1

   api_entries
   metrics_implement
   Instruction
   history_changelog

.. toctree::
   :hidden:

   autoapi/pyiqa/index

Citation
--------

If you use PyIQA in your research, please cite the toolbox.

::

   @misc{pyiqa,
     title={{IQA-PyTorch}: PyTorch Toolbox for Image Quality Assessment},
     author={Chaofeng Chen and Jiadi Mo},
     year={2022},
     howpublished = "[Online]. Available: \url{https://github.com/chaofengc/IQA-PyTorch}"
   }


If you use **TOPIQ**, please also cite the paper.
::

   @misc{chen2023topiq,
         title={TOPIQ: A Top-down Approach from Semantics to Distortions for Image Quality Assessment}, 
         author={Chaofeng Chen and Jiadi Mo and Jingwen Hou and Haoning Wu and Liang Liao and Wenxiu Sun and Qiong Yan and Weisi Lin},
         year={2023},
         eprint={2308.03060},
         archivePrefix={arXiv},
         primaryClass={cs.CV}
   }

   
Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
