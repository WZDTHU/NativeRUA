# Incorporated from NativeRUA e0190ddb, Apache-2.0; source: nativerua/benches/robocasa/__init__.py.
# Algorithm lineage and integration changes: docs/source-manifest.json.
"""RoboCasa365 with the PandaOmron mobile manipulator (one Panda arm on an Omron base).

The simulator runs in a server process of the RoboCasa environment (:mod:`.server`); the episode
side is :mod:`.session` and :mod:`.host`; cells see :mod:`.proxy`.  The test protocol is in
:mod:`.protocol`.  Keep this file free of imports (the server loads modules from here).
"""
