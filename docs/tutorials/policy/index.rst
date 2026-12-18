.. GPRS documentation master file, created by
   sphinx-quickstart on Thu Nov 26 22:16:13 2020.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Policy
================

For released simulation checkpoints, use the ACT, DP or SmolVLA guide.
ACT and DP use separate LeRobot environments for the v2.1 policy stack.
Use the main simulation environment for v3.0 data collection. The π0 and
π0.5 examples expect a checkpoint produced by the corresponding training
recipe. A successful evaluation run can still report a failed task.

.. toctree::
   :maxdepth: 1
   :caption: Policy(Train & Eval)

   your_own_policy
   act
   dp
   smolvla
   pi0
   pi05
   motus
