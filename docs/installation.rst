
Installation
============

This guide explains how to install VAMM.
Please note that VAMM has only been tested on Linux distributions.

Quick Installation
------------------

For the impatient among us, VAMM can be installed directly from the GitHub repository with ``pip``:

.. code-block:: console

   pip install "vamm @ git+https://github.com/fbmix/vamm.git"

For a more detailed installation guide, please read the :ref:`source-installation` section.

.. _source-installation:

Installation from Source
------------------------

Installing from source provides greater control over the installation process, different 
build configurations or a serial version.

Requirements
~~~~~~~~~~~~

Before installing VAMM, ensure that the following software is available:

* Python 3.9 or newer
* A C++ compiler with C++17 support, such as GNU ``g++``
* OpenMP
* Git

Getting the Source Code
~~~~~~~~~~~~~~~~~~~~~~~

Clone the repository recursively so that its required C++ submodules are
downloaded:

.. code-block:: console

   git clone --recursive https://github.com/fbmix/vamm.git
   cd vamm

If the repository was cloned without ``--recursive``, initialize the
submodules manually:

.. code-block:: console

   git submodule update --init

The submodules provide the required C++ libraries, including Eigen3 and a
subset of Boost.

Creating an Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A new environment is recommended for VAMM. Using Conda:

.. code-block:: console

   conda create -n vamm "python>=3.9,<3.15"
   conda activate vamm

Installing VAMM
~~~~~~~~~~~~~~~

From the root directory of the cloned repository, install VAMM with ``pip``:

.. code-block:: console

   pip install .

This command installs the Python dependencies and builds the C++ components
using ``pybind11``.

After installation, verify that the package can be imported:

.. code-block:: console

   python -c "import vamm; print('VAMM installed successfully')"

Installing an Editable Build
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For development, install VAMM in editable mode:

.. code-block:: console

   pip install -e .

An editable installation is useful when modifying the Python source code,
because changes can be tested without reinstalling the package. Changes to
the C++ code require rebuilding the package.

Build Configuration
~~~~~~~~~~~~~~~~~~~

By default, the C++ libraries are built using the ``Release`` configuration.

The available build configurations are:

* ``Release``
* ``Debug``
* ``RelWithDebInfo``
* ``MinSizeRel``

To change the build configuration, edit the ``build-type`` setting in
``pyproject.toml`` and reinstall the package:

.. code-block:: console

   pip install .

OpenMP and Serial Execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~

OpenMP is enabled by default to support parallel execution.

If a serial build is required, remove ``-fopenmp`` from
``extra_compile_args`` and ``-lgomp`` from all ``extra_link_args`` in
``setup.py``. Rebuild the package afterward:

.. code-block:: console

   pip install .

Troubleshooting
---------------

Missing Submodules
~~~~~~~~~~~~~~~~~~

If Eigen3 or Boost cannot be found during compilation, make sure the
repository submodules have been initialized:

.. code-block:: console

   git submodule update --init --recursive
