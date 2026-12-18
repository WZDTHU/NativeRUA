# Incorporated from NativeRUA e0190ddb, Apache-2.0; source: nativerua/errors.py.
# Algorithm lineage and integration changes: docs/source-manifest.json.
"""Errors shared by the host-side tools."""


class Refused(ValueError):
    """A request the tools turn down (bad or impossible arguments); the cell sees a ValueError."""
