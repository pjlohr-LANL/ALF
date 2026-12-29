.. _water-batched-dynamics:

Simple Water With Batching
==========================

After :doc:`simple_water`, try batching in ``examples/simple_water_multi_builder``.
In the CPU example, one ``simple_multi_condensed_phase_builder_task`` builds
five starting structures. ALF sends up to five trajectories to each
``mlmd_trajectories_task``, and TorchSim advances them together.
If fewer than five trajectories are ready, a partial batch can
launch after five seconds.

For curvature scoring or training with second derivatives, start from a fresh
copy of the CPU example and follow :ref:`hessian-workflows`.

Run It On A CPU
---------------

``master_config_cpu.json`` uses the quickstart's PySCF labels, small HIPPYNN models
and local threads. It adds TorchSim on the CPU and continues sampling after the
initial fit. Install both extras from the root of the ALF checkout.

.. code-block:: bash

   python -m pip install -e ".[full,torchsim]"

Run these commands from a fresh copy of ``examples/simple_water_multi_builder``.

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   python -m alframework --master master_config_cpu.json --test_builder --builder_count 5
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

``--check_config`` reports the batch width and how many builder tasks fill a
sampler batch. The first fit uses 15 labeled water dimers. ALF then samples up
to five trajectories at a time and requests another fit after 10 new labels.
The stopping threshold is 25 stored labels. A batch can take the total past
the threshold. Look under ``sampling_cpu/task-*/`` for trajectory metadata.

The small ensemble can give widely varying uncertainties. For this demonstration,
``mlmd_config_cpu.json`` sets ``Fscut`` to 0.005 eV/Å to encourage early
selection. See :doc:`../user_guide/acquisition` to choose cutoffs for your run.

Run It On GPUs
--------------

For GPUs, ``master_config.json`` keeps the Slurm profile, with ORCA labels and TorchSim on the sampler GPUs.
Install the ``torchsim`` extra in the sampler worker environment with the PyTorch build for your GPU. The Slurm
template requests four GPUs per sampler node and runs up to one worker per GPU. Adapt scheduler requests, worker
counts, and ``gpus_per_node`` together for your hardware, then follow :ref:`water-cluster-check` from a fresh copy
of the example.

``mlmd_config_alchemi.json`` holds the same settings with the ALCHEMI engine; set ``sampler_config_path`` to it
and install the ``alchemi`` extra to use it. See :ref:`samplers-multi-trajectory` for the engines and
:doc:`../user_guide/batching` for sizing.

.. _water-adaptive-recipes:

Let ALF Choose What To Build
----------------------------

To vary the starting structures on the CPU, follow the installation step
under `Run It On A CPU`_ and use ``master_config_adaptive_cpu.json`` in a
fresh copy of the example. The :ref:`adaptive builder <builders-adaptive>`
uses three recipes with equal starting shares in ``adaptive_builder_cpu.json``.

* ``two_waters`` builds a dimer using ``builder_config_cpu.json``.
* ``three_waters`` uses the same builder with three water molecules and
  a nine-atom limit.
* ``revisit`` starts from a sampled frame once both ensemble members have
  trained on its label
  (:ref:`builders-revisit`). Its settings are in ``revisit_builder_cpu.json``.

.. code-block:: bash

   python -m alframework --master master_config_adaptive_cpu.json --check_config
   python -m alframework --master master_config_adaptive_cpu.json --test_builder --builder_count 10
   OMP_NUM_THREADS=1 python -m alframework --master master_config_adaptive_cpu.json

**Check the preview.** In ``report.json``, look under ``metadata`` for
``adaptive_recipe`` and ``adaptive_recipe_probability``. Each draw has a
50% chance of producing a dimer and a 50% chance of producing a trimer.
The preview uses bootstrap IDs, so it cannot draw a revisit.

**Watch the run.** Look for ``adaptive recipes:`` in the log. The first
model has no frames to revisit. Once a later model has eligible frames,
the three probabilities should stay near one third each if the recipes
produce similar numbers of selections per trial. For the counts and
saved frames, see ``status_adaptive.txt`` and
``status_adaptive.txt.revisit_frames/``.

ALF requests another fit after 10 new labels. The stopping threshold is
65 stored labels. ``maximum_completed_QM`` limits how far labeling can
run ahead of training.

**Check the timing.** In ``mlmd_config_adaptive_cpu.json``, ``min_time``
is 0.01 ps for all three recipes. With a time step of 0.25 fs and checks
at steps 1, 6, 11 and so on, the first eligible check is at step 41
(0.01025 ps). The trajectory ends by step 200 (``maxt`` of 0.05 ps).
For longer runs, choose the delay and trajectory length together so the
atoms can move before the first eligible check.
