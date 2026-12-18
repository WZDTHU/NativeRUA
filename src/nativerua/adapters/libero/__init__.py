# Incorporated from NativeRUA e0190ddb, Apache-2.0; source: nativerua/benches/libero/__init__.py.
# Algorithm lineage and integration changes: docs/source-manifest.json.
"""LIBERO-PRO with LIBERO's Panda arm (fixed at a table, or on the floor).

The simulator runs in a server process of the LIBERO-PRO environment (:mod:`.server`); the episode
side is :mod:`.session`; cells see :mod:`.proxy`.  The test protocol is in
:mod:`.protocol`.  Keep this file free of imports (the server loads modules from here).
"""
