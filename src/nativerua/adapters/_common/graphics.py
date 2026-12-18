"""Shared access to the existing, verified UUID-based graphics admission.

The implementation stays at its original module path so existing adapters and
renderer subprocess commands keep their exact execution path.
"""
from nativerua.adapters.robodojo.graphics import configure, choose_renderer, select_driver

__all__ = ["configure", "choose_renderer", "select_driver"]
