Examples
========

This page introduces the typical usage of VAMM and gives some examples.


Minimum Working Example
-----------------------

The following example illustrates the basic usage of fitting a Gaussian mixture model with diagonal covariances:

.. code-block:: python

   from vamm import Gaussian
   from sklearn.datasets import make_moons

   X, _ = make_moons(n_samples=20000, noise=0.2, random_state=42)

   # X contains the dataset: one observation per row, one feature per column
   N, D = X.shape

   model = Gaussian(
       C=200,   # number of components
       D=D,     # input dimension
       covariance_type = "diagonal",
   )
   obj, logs = model.fit(X)
   print(logs)  # training history
   print(obj)   # final training objective

Running the Demo
----------------

In the GitHub repository, a demo is available at:

`examples/demo.py <https://github.com/fbmix/vamm/blob/main/examples/demo.py>`_

After installing VAMM, you can run the demo:

.. code-block:: console
   
   cd examples
   python demo.py

The demo uses a dataset of handwritten digits and fits various mixture models to this dataset.
It then prints the final training objectives produced by the different models.