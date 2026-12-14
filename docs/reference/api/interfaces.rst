##########
Interfaces
##########

The NRTK API provides object-oriented functor interfaces for image and video perturbation.
``PerturbImage`` defines how to perturb an image, and ``PerturbVideo`` defines how to perturb
a stream of ``VideoFrame`` objects. The ``PerturbImageFactory`` interface defines the contract for
varying specified parameters of a particular perturber.

These interfaces are based on the plugin and configuration features provided by
`SMQTK-Core <https://github.com/Kitware/SMQTK-Core>`_, to allow convenient hooks into implementation, discoverability,
and factory generation from runtime configuration. This allows for both opaque discovery of interface implementations
from a class-method on the interface class object, as well as instantiation of a concrete instance via a JSON-like
configuration fed in from an outside resource.

.. figure:: /figures/api-docs-fig-01.svg

   Figure 1: Abstract Interface Inheritance.

.. When adding new classes within interfaces, sort them alphabetically.

------------------
Image Perturbation
------------------

PerturbImage
------------
.. autoclass:: nrtk.interfaces.PerturbImage
   :members:
   :special-members:

------------------
Video Perturbation
------------------

PerturbVideo
------------
.. autoclass:: nrtk.interfaces.PerturbVideo
   :members:
   :special-members:

VideoFrame
----------
.. autoclass:: nrtk.interfaces.VideoFrame
   :members:

--------------------
Perturbation Factory
--------------------

PerturbFactory
--------------
.. autoclass:: nrtk.interfaces.PerturbFactory
   :members:
   :special-members:

PerturbImageFactory
-------------------
.. autoclass:: nrtk.interfaces.PerturbImageFactory
   :members:
   :special-members:
   :exclude-members: __init_subclass__, __new__
