"""Isolated, strictly compliant RoboDojo control and pure-RGB perception stack.

Kept separate from ``nativerua.robot`` so RoboTwin 2.0, LIBERO, and other benchmarks
remain completely unaffected while RoboDojo's XPolicyLab adapter runs with zero
rollout-tuned heuristics, zero object-word perception branches, and strict public
observation whitelisting.
"""
