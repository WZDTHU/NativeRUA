"""Host the native simulator; stdout FD is reserved for the private RPC channel."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback


# The existing wire operation stays stable; only the internal Python method is renamed.
WIRE_METHODS = {'hexa_call': 'arm_call'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--artifacts', required=True)
    args = parser.parse_args()
    channel = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    # C++ renderer/native printfs must not corrupt JSON framing.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    spec = json.loads(Path(args.spec).read_text())
    source = spec['backend'].get('source')
    if source:
        sys.path.insert(0, source)
        sys.path.insert(0, str(Path(source)/'src'))

    from nativerua.adapters.registry import load_backend
    backend = None
    try:
        backend = load_backend(spec, Path(args.artifacts))
        channel.write(json.dumps({'kind': 'ready'})+'\n')
        for raw in sys.stdin:
            message = json.loads(raw)
            operation = message['op']
            if operation == 'close' and getattr(backend, 'shutdown_exits_process', False) is True:
                # Some native apps exit Python during close(), before a final RPC can be sent.
                # This receipt accepts shutdown only; the owner still waits for the real exit.
                channel.write(json.dumps({'id': message['id'], 'ok': True,
                                          'result': {'shutdown_accepted': True}}, allow_nan=False)+'\n')
                channel.flush()
                try:
                    backend.close()
                finally:
                    backend = None
                break
            try:
                if operation not in {'describe','reset','read_state','capture','step','finalize','close',
                                     'native_joint_step','hexa_call','realtime_spend'}:
                    raise ValueError('Unknown native operation')
                value = getattr(backend, WIRE_METHODS.get(operation, operation))(**message.get('params', {}))
                reply = {'id': message['id'], 'ok': True, 'result': value}
            except Exception as error:
                reply = {'id': message['id'], 'ok': False, 'error': {
                    'type': type(error).__name__, 'message': str(error),
                    'traceback': traceback.format_exc()}}
            channel.write(json.dumps(reply, allow_nan=False)+'\n')
            if operation == 'close':
                backend = None
                break
    except BaseException as error:
        channel.write(json.dumps({'kind': 'startup_error', 'error': {
            'type': type(error).__name__, 'message': str(error),
            'traceback': traceback.format_exc()}})+'\n')
        raise
    finally:
        if backend is not None:
            backend.close()


if __name__ == '__main__':
    main()
