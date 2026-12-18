"""Bounded, ordered RPC to one native process in its existing official environment."""
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time

from nativerua.core.errors import HarnessError


class NativeSession:
    def __init__(self, spec, artifacts):
        self.spec = spec
        self.artifacts = Path(artifacts).resolve()
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.spec_path = self.artifacts/'episode-spec.json'
        self.spec_path.write_text(json.dumps(spec, indent=2)+'\n')
        self.sequence = 0
        self.closed = False
        self.fault = None
        config = spec['backend']
        env = os.environ.copy()
        inherited_lease = env.get('CUDA_VISIBLE_DEVICES','').split(',')
        requested_gpu = config.get('gpu_uuid')
        if requested_gpu and any(x.startswith('GPU-') for x in inherited_lease) and requested_gpu not in inherited_lease:
            raise HarnessError('incompatible_gpu_lease','Requested GPU UUID is outside inherited CUDA lease')
        env.update(config.get('env', {}))
        python = config.get('python', sys.executable)
        env['PATH'] = os.pathsep.join([str(Path(python).absolute().parent), env.get('PATH', '')])
        if config.get('library_dirs'):
            env['LD_LIBRARY_PATH'] = os.pathsep.join([*config['library_dirs'],env.get('LD_LIBRARY_PATH','')])
        from nativerua.resources import PACKAGE_ROOT
        package_root = str(PACKAGE_ROOT.parent)
        env['PYTHONPATH'] = os.pathsep.join([package_root, env.get('PYTHONPATH', '')])
        if config.get('gpu_uuid'):
            env['CUDA_VISIBLE_DEVICES'] = config['gpu_uuid']
        self.log = (self.artifacts/'native.log').open('wb')
        self.process = subprocess.Popen([
            python, '-B', '-u', '-m', 'nativerua.adapters._common.worker',
            '--spec', str(self.spec_path), '--artifacts', str(self.artifacts)],
            cwd=config.get('source', package_root), env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            start_new_session=True)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.buffer = bytearray()
        try:
            ready = self._read(config.get('startup_timeout_s', 240))
            if ready.get('kind') != 'ready':
                raise HarnessError('native_startup', str(ready), details={'log': str(self.artifacts/'native.log')})
        except BaseException as error:
            self.fault = {'operation': 'startup', 'error': str(error)}
            self.close(force=True)
            raise

    def _read(self, timeout):
        deadline = time.monotonic()+timeout
        while True:
            if b'\n' in self.buffer:
                line, _, remaining = self.buffer.partition(b'\n')
                self.buffer = bytearray(remaining)
                try:
                    return json.loads(line)
                except (ValueError,UnicodeError) as error:
                    raise HarnessError('infrastructure_rpc_framing','Invalid native JSON framing') from error
            remaining = deadline-time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise HarnessError('ambiguous_native_timeout', 'Native receipt timed out; do not replay the action',
                                   details={'pid': self.process.pid, 'log': str(self.artifacts/'native.log')})
            block = os.read(self.process.stdout.fileno(), 65536)
            if not block:
                self.eof_initial_returncode = self.process.poll()
                returncode = self.eof_initial_returncode
                if returncode is None:
                    try:
                        returncode = self.process.wait(timeout=.2)
                    except subprocess.TimeoutExpired:
                        pass
                code = 'infrastructure_native_process_exited' if returncode is not None else 'infrastructure_native_pipe_eof'
                message = f'Native worker exited with return code {returncode}' if returncode is not None else 'Native stdout pipe EOF; process exit is not yet confirmed'
                raise HarnessError(code, message, details={'pid': self.process.pid, 'returncode': returncode,
                                   'eof_initial_returncode': self.eof_initial_returncode, 'log': str(self.artifacts/'native.log')})
            self.buffer.extend(block)
            if len(self.buffer)>32*1024*1024:
                raise HarnessError('infrastructure_rpc_framing','Native response exceeded the protocol bound')

    def call(self, native_operation, **params):
        if self.closed:
            raise HarnessError('session_closed', 'Native session is closed')
        if self.fault:
            raise HarnessError('ambiguous_session_fault','Native channel is faulted; reconcile instead of resending',details=self.fault)
        self.sequence += 1
        ident = f'rpc-{self.sequence:08d}'
        request = {'id': ident, 'op': native_operation, 'params': params}
        try:
            data=(json.dumps(request, allow_nan=False)+'\n').encode()
        except (ValueError,TypeError) as error:
            raise HarnessError('invalid_argument','Native arguments must be finite JSON values',retryable=True) from error
        try:
            self.process.stdin.write(data)
            self.process.stdin.flush()
            response = self._read(self.spec['backend'].get('request_timeout_s', 120))
            if response.get('id') != ident:
                raise HarnessError('ambiguous_rpc_order', 'Mismatched native receipt; do not replay')
        except Exception as error:
            self.fault={'operation':native_operation,'rpc_id':ident,'error':str(error)}
            raise HarnessError('ambiguous_native_channel','Native receipt cannot be reconciled automatically',details=self.fault) from error
        if not response.get('ok'):
            error = response.get('error', {})
            message = error.get('message', str(error))
            code = message.partition(':')[0]
            if code not in {'infrastructure_failure', 'ambiguous_action', 'episode_terminated',
                            'stale_state', 'unreachable', 'invalid_targets', 'invalid_arm',
                            'invalid_gripper', 'joint_jump', 'invalid_pose', 'calibration_unavailable'}:
                code = 'native_error'
            if 'ambiguous' in code or 'infrastructure' in code:
                self.fault={'operation':native_operation,'rpc_id':ident,'error':error}
            raise HarnessError(code, message, details=error)
        return response['result']

    def close(self, force=False):
        if self.closed:
            return
        strict = self.spec['backend'].get('strict_shutdown') is True
        prior_fault = bool(self.fault)
        cleanup_signals = []
        if not force and not self.fault and self.process.poll() is None:
            try:
                self.call('close')
            except Exception as error:
                if strict and not self.fault:
                    self.fault = {'operation': 'close', 'rpc_id': f'rpc-{self.sequence:08d}', 'error': str(error)}
        self.closed = True
        if self.process.poll() is None:
            if force or self.fault:
                try:
                    cleanup_signals.append('SIGTERM')
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                self.process.wait(timeout=self.spec['backend'].get('close_timeout_s', 10))
            except subprocess.TimeoutExpired:
                cleanup_signals.append('SIGTERM')
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    cleanup_signals.append('SIGKILL')
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=10)
        self.selector.close()
        for stream in (self.process.stdin,self.process.stdout,self.log):
            try:
                stream.close()
            except (BrokenPipeError,OSError):
                pass
        report = {'pid': self.process.pid, 'eof_initial_returncode': getattr(self, 'eof_initial_returncode', None),
                  'final_returncode': self.process.poll(), 'force': force, 'fault': self.fault,
                  'cleanup_signal_requests': cleanup_signals, 'signal_request_source': 'NativeSession.close'}
        try:
            (self.artifacts/'native-exit.json').write_text(json.dumps(report, indent=2)+'\n')
        except OSError:
            if not self.fault and not force:
                raise
        if strict and not (force or prior_fault) and (report['fault'] or report['final_returncode'] != 0 or cleanup_signals):
            raise HarnessError('infrastructure_native_shutdown',
                               'Native worker shutdown did not complete cleanly; see native-exit.json', details=report)
