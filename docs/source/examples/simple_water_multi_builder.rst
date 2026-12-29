.. _water-batched-dynamics:

Simple Water With Batching
==========================

Once :doc:`simple_water` runs, ``examples/simple_water_multi_builder`` introduces batching. Each
``simple_multi_condensed_phase_builder_task`` builds five water structures. ALF buffers them and submits up to
five trajectories to each ``mlmd_trajectories_task``, and TorchSim advances them together. A partial batch can
launch after five seconds.

Run It On A CPU
---------------

``master_config_cpu.json`` uses the quickstart's PySCF labels, small HIPPYNN models, and local threads, and adds
TorchSim on the CPU. Unlike the quickstart, it keeps going after the initial fit, so you can watch batched
sampling select frames for labeling. Install the ``torchsim`` extra as well as ``full``, then from a fresh copy of
the example:

.. code-block:: bash

   python -m pip install -e ".[full,torchsim]"
   python -m alframework --master master_config_cpu.json --check_config
   python -m alframework --master master_config_cpu.json --test_builder --builder_count 5
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

``--check_config`` reports the batch width and that one builder task fills a sampler batch. The run labels 15
bootstrap dimers and trains, samples batches of five trajectories with that model, labels the frames they
select, retrains after 10 new labels, and stops at 25, in a few minutes on one core. Each sampler task writes one
metadata file per trajectory under ``sampling_cpu/task-*/``.

Models trained on so few labels can differ widely in how much they disagree, so ``mlmd_config_cpu.json`` sets
``Fscut`` below that range and every trajectory selects a frame. That keeps the demonstration reliable, but it
isn't a cutoff to use for real models. See :doc:`../user_guide/acquisition` for choosing cutoffs.

Let ALF Choose What To Build
----------------------------

``master_config_adaptive_cpu.json`` runs the same water system with the adaptive builder
(:ref:`builders-adaptive`). ``adaptive_builder_cpu.json`` lists three recipes:

* ``two_waters`` uses ``builder_config_cpu.json`` as it is.
* ``three_waters`` replaces two settings of that file to build three molecules.
* ``revisit`` starts from frames that sampling already sent to QM (:ref:`builders-revisit`).
  Its settings are in ``revisit_builder_cpu.json``.

.. code-block:: bash

   python -m alframework --master master_config_adaptive_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_adaptive_cpu.json

The run stops at 65 labels, after several retrainings. ``maximum_completed_QM`` keeps the first model from sampling far
ahead of them. The bootstrap and the first model have no frames to revisit, and ALF prints the ``revisit`` recipe with
probability 0. From the second model on, look for its share in the lines that start with ``adaptive recipes:``, followed
by each recipe's labels and trials. ``status_adaptive.txt`` holds the same numbers, and
``status_adaptive.txt.revisit_frames/`` holds the frames.

``mlmd_config_adaptive_cpu.json`` sets ``min_time`` to 0.01 ps, to keep the demonstration short. Atoms barely move in
that time, so use a longer one in a real run.

``Fscut`` is as low as in the first run, so every recipe's trajectories select a frame and the probabilities stay near
the starting shares. With cutoffs for a real model, they move toward the recipes that find more uncertain frames.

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
