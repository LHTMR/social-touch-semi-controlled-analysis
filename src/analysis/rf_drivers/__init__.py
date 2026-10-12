"""RF driver analysis: receptive-field map descriptors against touch speed,
neuron type, recording site and local skin curvature.

Foundation layer and map descriptors (no statistics):

- ``config``             — strict, frozen configuration read with ruamel.yaml
- ``interpreter_guard``  — refuses to run on another checkout's ``analysis``
- ``curvature``          — local skin curvature at an explicit scale (jet fit)
- ``io``                 — read-only, validating loaders for the session mesh,
  the per-touch footprints, the per-touch table, the stored RF maps and the
  neuron metadata
- ``parity``             — gate: the stored ``all`` RF map is rebuilt from the
  per-touch footprints and compared with the stored one
- ``simulate``           — synthetic sessions written in the schema ``io`` reads
- ``descriptors``        — descriptors of a per-vertex map (areas, effective
  area, centroid, widths, elongation, hotspots) with their censoring records

The package reads the pipeline's outputs and never writes into them. It imports
``analysis.pipeline.shared_constants`` and ``analysis.pipeline.output_dirs``
only: importing anything under ``analysis.receptive_field_mapping`` executes
that package's ``__init__`` and with it the boundary code and the viewers.

Nothing is imported eagerly here; import the submodule you need.
"""
