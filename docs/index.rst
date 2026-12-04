Welcome to VAMM's documentation!
================================


**Variational Accelerated Mixture Models (VAMM)** is a Python/C++ package 
for truncated variational optimization of
mixture models. It is designed for high-dimensional, large
datasets and large models with many (many, many...) mixture components.

VAMM combines a user-friendly Python interface with a high-performance C++
implementation and parallel execution.

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   installation
   examples
   modules


Overview
--------

Mixture models are well-known statistical data models, capable of a large variety of tasks.
With increasing number of mixture components, they can effectively model complex data distributions.
But fitting large mixture models to large and high-dimensional datasets in the conventional way can become computationally very expensive.
VAMM addresses this challenge using truncated variational optimization, focusing
computation on the most relevant mixture components during inference. This leads to a *sublinear* scaling with model and dataset size.

VAMM is intended for users who need:

* highly scalable mixture-model inference
* support for high-dimensional and large-scale datasets
* a Python API backed by optimized C++ code
* OpenMP parallel execution and
* an implementation suitable for research and experimentation.

Getting started
---------------

New users can follow the documentation in this order:

#. Read the :doc:`installation` guide to install VAMM.
#. Check out the examples in :doc:`examples`.
#. Consult the :doc:`modules` API reference for further information on how to use VAMM.


Project background
------------------

VAMM is an ongoing research software project on scalable variational
mixture modeling. The mathematical and algorithmic details are described in
the related publications referenced by the project.

For implementation details, development information, and the latest source
code, visit the `VAMM GitHub repository`_.

.. _VAMM GitHub repository: https://github.com/fbmix/vamm

Contributing
------------

Contributions are welcome, including bug reports, feature requests and
documentation improvements. Please use the `GitHub
repository`_ to open an issue or submit a pull request.

.. _GitHub repository: https://github.com/fbmix/vamm

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`