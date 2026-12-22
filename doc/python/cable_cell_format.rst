.. _pycablecellformat:

Description Format
==================

Arbor provides readers and writers for describing :ref:`label dictionaries <labels>`,
:ref:`decoration objects <cablecell-decoration>`, :ref:`morphologies <morph>` and
:ref:`cable cells <cablecell>`, referred to here as *arbor-components*.

A detailed description of the s-expression format used to describe each of these components
can be found :ref:`here <formatcablecell>`.

The arbor-components and meta-data
----------------------------------
.. currentmodule:: arbor

.. py:class:: component_meta_data

   .. py:attribute:: string version

      Stores the version of the format being used.

.. py:class:: cable_component

   .. py:attribute:: component_meta_data meta_data

      Stores meta-data pertaining to the description of a cable cell component.

   .. py:attribute:: component

      Stores one of :class:`decor`, :class:`label_dict`, :class:`morphology` or :class:`cable_cell`.

Reading and writing arbor-components
------------------------------------

.. py:function:: load_component(filename_or_descriptor)

   Load :class:`cable_component` (decor, morphology, label_dict, cable_cell) from file.

   :param filename_or_descriptor: the name of the file containing the component
     description, or an open file object to read from.
   :rtype: :class:`cable_component`

.. py:function:: write_component(object, filename_or_descriptor)

   Write the :class:`cable_component` to file.

   :param cable_component object: the component to be written.
   :param filename_or_descriptor: the name of the file, or an open file object to
     write to.

   .. Note::

      Decorations placed without a label (for example ``decor.place(locset,
      i_clamp)``) cannot be written: the writer requires the placement label and
      raises an internal error without it.

.. py:function:: write_component(object, filename_or_descriptor)
   :noindex:

   Write the :class:`decor` to file. Use the most recent version of the cable cell format to construct the metadata.

   :param decor object: the decor to be written to file.
   :param filename_or_descriptor: the name of the file, or an open file object to write to.

.. py:function:: write_component(object, filename_or_descriptor)
   :noindex:

   Write the :class:`label_dict` to file. Use the most recent version of the cable cell format to construct the metadata.

   :param label_dict object: the label dictionary to be written to file.
   :param filename_or_descriptor: the name of the file, or an open file object to write to.

.. py:function:: write_component(object, filename_or_descriptor)
   :noindex:

   Write the :class:`morphology` to file. Use the most recent version of the cable cell format to construct the metadata.

   :param morphology object: the morphology to be written to file.
   :param filename_or_descriptor: the name of the file, or an open file object to write to.

.. py:function:: write_component(object, filename_or_descriptor)
   :noindex:

   Write the :class:`cable_cell` to file. Use the most recent version of the cable cell format to construct the metadata.

   :param cable_cell object: the cable_cell to be written to file.
   :param filename_or_descriptor: the name of the file, or an open file object to write to.
