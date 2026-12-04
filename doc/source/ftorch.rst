FTorch on Leonardo (CINECA)
==========================================

Installation of FTorch on the Leonardo supercomputer, using the ``PhenoNN``
virtual environment and the modules of ``modules.env``, followed by how to run
the provided examples on a GPU compute node.

.. contents::
   :local:
   :depth: 2

Paths used in this guide
========================

- Project directory: ``/leonardo_work/EUHPC_D36_053``
- PhenoNN (virtual environment and modules): ``/leonardo_work/EUHPC_D36_053/PhenoNN``
- FTorch source: ``/leonardo_work/EUHPC_D36_053/FTorch``
- FTorch installation: ``/leonardo_work/EUHPC_D36_053/FTorch/install``

.. note::

   On Leonardo the library is installed in ``lib64`` (not ``lib``).
   FTorch is built with CUDA support, so the executables that link to it
   can only **run on a GPU compute node** (the login nodes have no
   ``libcuda.so.1``).

Part 1: Installing FTorch
=========================

1. Load the modules and activate the environment
------------------------------------------------

.. code-block:: bash

   cd /leonardo_work/EUHPC_D36_053/PhenoNN
   source modules.env

This loads, among others: ``cuda/12.1``, ``gcc/12.2.0``, ``openmpi/4.1.6``,
``python/3.11.6``, ``cmake/3.27.7`` and ``cineca-ai/4.1.1`` (which provides
PyTorch). The ``PhenoNN`` virtual environment is activated by the script.

Check that PyTorch is available:

.. code-block:: bash

   python -c "import torch; print(torch.__version__)"

2. Install a recent CMake in the virtual environment
----------------------------------------------------

.. code-block:: bash

   export UV_LINK_MODE=copy
   uv pip install --force-reinstall --no-cache-dir cmake==3.29.2

   # Verify
   .venv/bin/cmake --version
   which cmake

``which cmake`` must point to
``/leonardo_work/EUHPC_D36_053/PhenoNN/.venv/bin/cmake``.
(The ``pip`` package may report version 3.29.0: this is fine.)

3. Get the FTorch source
------------------------

.. code-block:: bash

   cd /leonardo_work/EUHPC_D36_053
   git clone git@github.com:Cambridge-ICCS/FTorch.git
   cd FTorch
   mkdir build
   cd build

4. Configure
------------

.. code-block:: bash

   export PATH="/leonardo_work/EUHPC_D36_053/PhenoNN/.venv/bin:$PATH"
   export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
   echo $CUDA_HOME

   cmake .. \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
     -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME

.. note::

   - ``Automatic GPU detection failed. Building for common architectures`` is
     normal on a login node: the code is compiled for several GPU
     architectures. To restrict it to the A100 GPUs of Leonardo, run
     ``export TORCH_CUDA_ARCH_LIST="8.0"`` before ``cmake``.
   - The warning ``static library kineto_LIBRARY-NOTFOUND not found`` is
     harmless.

5. Build and install
--------------------

.. code-block:: bash

   cmake --build .
   cmake --install . --prefix /leonardo_work/EUHPC_D36_053/FTorch/install

The installation directory then contains:

- ``lib64/libftorch.so``: the library,
- ``include/ftorch/*.mod``: the Fortran modules,
- ``include/ctorch.h``: the C header.

Check with ``ls /leonardo_work/EUHPC_D36_053/FTorch/install/lib64``.

.. tip::

   To install in ``lib`` instead of ``lib64``, add
   ``-DCMAKE_INSTALL_LIBDIR=lib`` to the ``cmake`` configuration command.

6. Set the runtime environment
------------------------------

.. code-block:: bash

   export FTORCH_HOME=/leonardo_work/EUHPC_D36_053/FTorch/install
   export LD_LIBRARY_PATH=$FTORCH_HOME/lib64:$LD_LIBRARY_PATH

Complete installation script
----------------------------

.. code-block:: bash

   #!/usr/bin/env bash

   # Modules and environment
   cd /leonardo_work/EUHPC_D36_053/PhenoNN
   source modules.env

   # Recent cmake in the environment
   export UV_LINK_MODE=copy
   uv pip install --force-reinstall --no-cache-dir cmake==3.29.2
   export PATH="/leonardo_work/EUHPC_D36_053/PhenoNN/.venv/bin:$PATH"

   # Source
   cd /leonardo_work/EUHPC_D36_053
   git clone git@github.com:Cambridge-ICCS/FTorch.git
   mkdir -p FTorch/build
   cd FTorch/build

   # Configure, build, install
   export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
   cmake .. \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
     -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME

   cmake --build .
   cmake --install . --prefix /leonardo_work/EUHPC_D36_053/FTorch/install

Part 2: Running the examples
============================

Compilation and running
-----------------------

- **Compile** on the login node. The linker prints this warning, which can be
  ignored::

     ld: warning: libcuda.so.1, needed by .../libftorch.so, not found
     (try using -rpath or -rpath-link)

- **Run** on a GPU compute node. On a login node the program stops with::

     error while loading shared libraries: libcuda.so.1: cannot open shared object file

Interactive session on a compute node:

.. code-block:: bash

   srun -A EUHPC_D36_053 -p boost_usr_prod --qos=boost_qos_dbg \
        --gres=gpu:1 -n 1 -c 8 -t 00:30:00 --pty bash

   # then, on the compute node
   export LD_LIBRARY_PATH=/leonardo_work/EUHPC_D36_053/FTorch/install/lib64:$LD_LIBRARY_PATH

If a library is missing on the compute node, load the modules again with
``source /leonardo_work/EUHPC_D36_053/PhenoNN/modules.env``.

Batch script (``run_example.sh``, submit with ``sbatch run_example.sh``):

.. code-block:: bash

   #!/bin/bash
   #SBATCH -A EUHPC_D36_053
   #SBATCH -p boost_usr_prod
   #SBATCH --qos=boost_qos_dbg
   #SBATCH --gres=gpu:1
   #SBATCH -n 1
   #SBATCH -c 8
   #SBATCH -t 00:10:00
   #SBATCH -o ftorch_example.out

   source /leonardo_work/EUHPC_D36_053/PhenoNN/modules.env
   export LD_LIBRARY_PATH=/leonardo_work/EUHPC_D36_053/FTorch/install/lib64:$LD_LIBRARY_PATH

   cd /leonardo_work/EUHPC_D36_053/FTorch/examples/01_Tensor
   ./tensor_manipulation

``boost_qos_dbg`` is the queue for short tests; remove ``--qos`` for longer
jobs.

Example 1: Tensor manipulation (``01_Tensor``)
----------------------------------------------

Creates, manipulates and destroys ``torch_tensor`` objects from Fortran.
No model is needed.

On the login node, compile:

.. code-block:: bash

   export FTORCH_HOME=/leonardo_work/EUHPC_D36_053/FTorch/install
   export LD_LIBRARY_PATH=$FTORCH_HOME/lib64:$LD_LIBRARY_PATH

   cd /leonardo_work/EUHPC_D36_053/FTorch/examples/01_Tensor

   gfortran -o tensor_manipulation tensor_manipulation.f90 \
     -I$FTORCH_HOME/include/ftorch \
     -L$FTORCH_HOME/lib64 \
     -lftorch

On a compute node, run:

.. code-block:: bash

   ./tensor_manipulation

Expected output::

   Shape of the ones tensor:                    2                    3
   Stride of the ones tensor:                    3                    1
   Contents of the ones tensor:
   1  1  1
   1  1  1
   [ CPUFloatType{2,3} ]

   Contents of second input tensor, b:
   1  3  5
   2  4  6
   [ CPUFloatType{2,3} ]
   Shape of the second tensor from Fortran array:                    2                    3
   Stride of the second tensor from Fortran array:                    1                    2

   Sum of input tensors:
      2.0   4.0   6.0
      3.0   5.0   7.0

   Mean value:
      4.5

   Tensor manipulation example ran successfully

Example 2: SimpleNet (``02_SimpleNet``)
---------------------------------------

A very simple PyTorch network (one linear layer multiplying a vector of
length 5 by 2) is defined in Python, saved as a TorchScript model, and then
called from Fortran.

**Step 1: create the PyTorch model** (login node, CPU)

.. code-block:: bash

   cd /leonardo_work/EUHPC_D36_053/FTorch/examples/02_SimpleNet
   python simplenet.py

Expected output: ``Model output: tensor([0., 2., 4., 6., 8.])``.
This creates ``pytorch_simplenet_model_cpu.pt``.

**Step 2: convert the model to TorchScript**

.. code-block:: bash

   python pt2ts.py

Check the name of the saved file in the message printed by the script. In some
versions of FTorch it is ``saved_simplenet_model_cpu.pt``, whereas
``simplenet_infer_python.py`` and the README expect
``torchscript_simplenet_model_cpu.pt``. In that case, change the output
filename in ``pt2ts.py`` (find it with ``grep -n saved_ pt2ts.py``) so that the
script prints::

   Saved model to TorchScript in 'torchscript_simplenet_model_cpu.pt'.

**Step 3: check the TorchScript model from Python**

.. code-block:: bash

   python simplenet_infer_python.py

Expected output::

   Model parameters:
   Parameter: _fwd_seq.0.weight
   tensor([[2., 0., 0., 0., 0.],
           [0., 2., 0., 0., 0.],
           [0., 0., 2., 0., 0.],
           [0., 0., 0., 2., 0.],
           [0., 0., 0., 0., 2.]])
   Model output: tensor([[0., 2., 4., 6., 8.]])

.. note::

   The option ``--filepath`` of this script is a *directory*, not a file:
   the filename ``torchscript_simplenet_model_cpu.pt`` is added to it.

**Step 4: compile the Fortran code** (login node)

Edit the paths of the ``Makefile``, using ``lib64``:

.. code-block:: makefile

   # compiler
   FC = gfortran

   # compile flags
   FCFLAGS = -O3 -I/leonardo_work/EUHPC_D36_053/FTorch/install/include/ftorch

   # link flags
   LDFLAGS = -L/leonardo_work/EUHPC_D36_053/FTorch/install/lib64 -lftorch

   PROGRAM = simplenet_infer_fortran
   SRC = simplenet_infer_fortran.f90
   OBJECTS = $(SRC:.f90=.o)

   all: $(PROGRAM)

   $(PROGRAM): $(OBJECTS)
    $(FC) $(FCFLAGS) -o $@ $^ $(LDFLAGS)

   %.o: %.f90
    $(FC) $(FCFLAGS) -c $<

   run: $(PROGRAM)
    LD_LIBRARY_PATH=/leonardo_work/EUHPC_D36_053/FTorch/install/lib64:$$LD_LIBRARY_PATH ./$(PROGRAM) torchscript_simplenet_model_cpu.pt

   clean:
    rm -f *.o *.mod $(PROGRAM)

   .PHONY: all run clean

.. warning::

   The command lines in a Makefile must start with a **TAB** character,
   not spaces.

Then compile:

.. code-block:: bash

   make

**Step 5: run the Fortran program** (GPU compute node)

The program needs the TorchScript model file as argument:

.. code-block:: bash

   ./simplenet_infer_fortran torchscript_simplenet_model_cpu.pt

Expected output::

   Model parameters:
   _fwd_seq.0.weight:
   2  0  0  0  0
   0  2  0  0  0
   0  0  2  0  0
   0  0  0  2  0
   0  0  0  0  2
   [ CPUFloatType{5,5} ]
   Model output:
      0.00000000       2.00000000       4.00000000       6.00000000       8.00000000
   PASSED :: [SimpleNet] relative tolerance =  0.1000E-04
   SimpleNet example ran successfully

If the model path is missing, the program stops with
``[ERROR]: open file failed because of errno 2 on fopen: No such file or
directory, file path:`` (empty path).

Summary of the commands:

.. code-block:: bash

   # login node
   python simplenet.py
   python pt2ts.py
   python simplenet_infer_python.py
   make

   # compute node (srun or sbatch)
   ./simplenet_infer_fortran torchscript_simplenet_model_cpu.pt

Example 3: ResNet-18 (``03_ResNet``)
------------------------------------

A pre-trained ResNet-18 (ImageNet) is saved as a TorchScript model in Python,
then used from Fortran to classify the image ``data/dog.jpg``.

**Step 1: install torchvision** (login node)

.. code-block:: bash

   python -c "import torch; print(torch.__version__)"

Install the ``torchvision`` version that matches this ``torch`` (for example
``0.16.x`` for ``torch 2.1.x``), **without dependencies**:

.. code-block:: bash

   uv pip install --no-deps torchvision==<matching version>
   python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"

.. warning::

   Do not run a plain ``uv pip install torchvision``: it also installs its
   own ``torch`` (with CUDA libraries) in the virtual environment, which
   replaces the PyTorch of the ``cineca-ai`` module that FTorch was built
   against, and breaks the imports. If it happened, uninstall the ``torch``,
   ``torchvision``, ``triton``, ``nvidia-*`` and ``cuda-*`` packages
   added by uv, then reinstall ``torchvision`` with ``--no-deps``.

   The warning ``Failed to load image Python extension ... undefined symbol``
   concerns only ``torchvision.io`` and can be ignored if the scripts run.

**Step 2: create the model and the TorchScript file** (login node)

The pre-trained weights are downloaded from the internet, which is
**not available on the compute nodes** (``Network is unreachable``).
Run the Python steps on the login node:

.. code-block:: bash

   cd /leonardo_work/EUHPC_D36_053/FTorch/examples/03_ResNet
   python resnet18.py
   python pt2ts.py

This creates ``pytorch_resnet18_input_tensor_cpu.pt`` and the TorchScript
model ``saved_resnet18_model_cpu.pt``. The weights are cached in
``~/.cache/torch/hub/checkpoints/``.

**Step 3: compile the Fortran code** (login node)

Use ``lib64`` in the ``Makefile``:

.. code-block:: makefile

   FCFLAGS = -O3 -I/leonardo_work/EUHPC_D36_053/FTorch/install/include/ftorch
   LDFLAGS = -L/leonardo_work/EUHPC_D36_053/FTorch/install/lib64 -lftorch

.. code-block:: bash

   make

**Step 4: run on a GPU compute node**

The program reads its input from ``../data/image_tensor.dat``, so it must be
run from a ``build`` subdirectory of ``03_ResNet``:

.. code-block:: bash

   srun -A EUHPC_D36_053 -p boost_usr_prod --qos=boost_qos_dbg \
        --gres=gpu:1 -n 1 -c 8 -t 00:30:00 --pty bash

   # on the compute node
   cd /leonardo_work/EUHPC_D36_053/FTorch/examples/03_ResNet
   mkdir -p build
   cd build
   export LD_LIBRARY_PATH=/leonardo_work/EUHPC_D36_053/FTorch/install/lib64:$LD_LIBRARY_PATH
   ../resnet_infer_fortran ../saved_resnet18_model_cpu.pt

Expected output::

   Top result

   Samoyed (id=         259 ), : probability =  0.884624064
   ResNet18 example ran successfully

Summary of the commands:

.. code-block:: bash

   # login node
   uv pip install --no-deps torchvision==<matching version>
   python resnet18.py
   python pt2ts.py
   make

   # compute node
   mkdir -p build && cd build
   ../resnet_infer_fortran ../saved_resnet18_model_cpu.pt

Troubleshooting
===============

``cannot find -lftorch``
   The library is in ``lib64``, not ``lib``. Use ``-L$FTORCH_HOME/lib64``
   and ``LD_LIBRARY_PATH=$FTORCH_HOME/lib64:...``.

``warning: libcuda.so.1 ... not found`` (at link time)
   Harmless on a login node. The executable is still created.

``error while loading shared libraries: libcuda.so.1`` (at run time)
   The program is run on a login node. Run it on a GPU compute node with
   ``srun`` or ``sbatch`` (see Part 2).

``error while loading shared libraries: libftorch.so``
   ``export LD_LIBRARY_PATH=/leonardo_work/EUHPC_D36_053/FTorch/install/lib64:$LD_LIBRARY_PATH``.

``Permission denied`` during ``cmake --install``
   Always use ``--prefix /leonardo_work/EUHPC_D36_053/FTorch/install``.

``Failed to hardlink files`` (uv)
   ``export UV_LINK_MODE=copy``.

``[ERROR]: open file failed ... file path:`` (empty)
   Pass the TorchScript model file as argument to the Fortran executable.

``The provided filename ... does not exist`` (Python)
   The TorchScript file name does not match the one expected by the script
   (see Example 2, step 2).

``make: *** No rule to make target 'run'``
   The Makefile has no ``run`` target: add it (see Example 2, step 4) or run
   the executable directly.

``No module named 'torch._custom_ops'`` (torchvision)
   A second ``torch`` was installed in the virtual environment by
   ``uv pip install torchvision``. Remove it and install ``torchvision``
   with ``--no-deps`` (see Example 3, step 1).

``Network is unreachable`` (download of the ResNet weights)
   The script is run on a compute node. Run ``resnet18.py`` on the login
   node.

``Cannot open file '../data/image_tensor.dat'``
   Run the program from the ``build`` subdirectory of ``03_ResNet``
   (see Example 3, step 4).

Verification checklist
======================

- [ ] ``which cmake`` points to ``PhenoNN/.venv/bin/cmake``
- [ ] ``ls $FTORCH_HOME/lib64/libftorch.so`` exists
- [ ] ``01_Tensor`` prints ``Tensor manipulation example ran successfully`` on a compute node
- [ ] ``02_SimpleNet`` prints ``PASSED`` on a compute node and the same output in Python
- [ ] ``03_ResNet`` identifies the image as ``Samoyed`` (id 259) on a compute node
