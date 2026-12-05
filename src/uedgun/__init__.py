"""uedgun -- scripted electrostatics and beam dynamics of a 100 kV DC photogun.

Pure-Python modules (importable without FEMM, Poisson Superfish or ASTRA):

    femm_interface    geometry primitives, fillets, model checks
                      (the FEMM session itself needs pyFEMM + FEMM 4.2)
    geometry_builder  provenance-tagged config loader and the model builders
    profiles          user-supplied electrode profile files (format + checks)
    superfish_export  POISSON .am / SF7 .in7 writers and the OUTSF7 parser
    compare_femm_poisson.compare_axis   FEMM-vs-POISSON comparison metrics
    particle_tracking FieldMap + relativistic RK4 single-electron push
    solenoid_field    exact thick-solenoid field + Biot-Savart check
    run_astra / astra_beamline / export_astra   ASTRA deck writers and parsers

Tool-driving entry points are run as ``python -m uedgun.<module>``.
"""

__version__ = "1.0.0"
