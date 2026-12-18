"""A backend is a module containing Backend(spec, artifacts), not another loop."""
import importlib
import re

BACKENDS = {
    'libero': 'nativerua.adapters.libero.backend',
    'robodojo': 'nativerua.adapters.robodojo.backend',
    'behavior': 'nativerua.adapters.behavior.backend',
}


def register_backend(name, module):
    if not re.fullmatch(r'[a-z][a-z0-9_]*', name):
        raise ValueError('invalid backend name')
    if name in BACKENDS and BACKENDS[name] != module:
        raise ValueError('backend name already registered')
    BACKENDS[name] = module


def load_backend(spec, artifacts):
    config = spec['backend']
    name = config['name']
    module = config.get('module') or BACKENDS.get(name)
    if module is None:
        raise ValueError(f'Unknown backend {name!r}; provide backend.module or register it')
    return importlib.import_module(module).Backend(spec, artifacts)
