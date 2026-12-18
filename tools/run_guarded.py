"""Run one validation process and record its actual GPU UUIDs and descendants."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

from tools.gpu_evidence import classify_allocations, load_baseline


def children():
    rows={}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            if path.stat().st_uid!=os.getuid():continue
            fields=(path/'stat').read_text().rsplit(') ',1)[1].split()
            rows[int(path.name)]={'ppid':int(fields[1]),'start':fields[19]}
        except (OSError,ValueError,IndexError):continue
    found=set()
    while True:
        new={p for p,r in rows.items() if r['ppid']==os.getpid() or r['ppid'] in found}-found
        if not new:break
        found.update(new)
    return {p:rows[p] for p in found}


def terminate_owned():
    tracked=children()
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for pid,row in tracked.items():
            try:
                fields=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
                if fields[19]==row['start'] and Path(f'/proc/{pid}').stat().st_uid==os.getuid():
                    os.kill(pid,sig)
            except (OSError,ValueError,IndexError):pass
        until=time.monotonic()+3
        while time.monotonic()<until and any(Path(f'/proc/{p}').exists() for p in tracked):
            time.sleep(.1)


def reap_exited_children(*, known_processes=()):
    """Reap exited direct descendants after every known Popen has been waited.

    Never consume a known Popen's status before its wait() records returncode.
    Live children remain visible to the caller's cleanup-failure check. This
    sends no signals, uses no waitpid(-1), and never treats a zombie as absent.
    """
    if any(process.returncode is None for process in known_processes):
        raise RuntimeError('Wait every known Popen before reaping adopted children')
    reaped=[]
    while True:
        collected=False
        for pid,row in children().items():
            if row['ppid']!=os.getpid():continue
            path=Path('/proc')/str(pid)
            try:
                fields=(path/'stat').read_text().rsplit(') ',1)[1].split()
                if fields[19]!=row['start'] or path.stat().st_uid!=os.getuid():continue
                got,status=os.waitpid(pid,os.WNOHANG)
            except (ChildProcessError,FileNotFoundError,ProcessLookupError):continue
            if got:
                reaped.append({'pid':got,'start_ticks':int(row['start']),
                               'returncode':os.waitstatus_to_exitcode(status)})
                collected=True
        if not collected:return reaped


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True);ap.add_argument('--timeout',type=float,default=600)
    ap.add_argument('--allowed-uuids',default=os.environ.get('CUDA_VISIBLE_DEVICES',''))
    ap.add_argument('--gpu-enumeration-baseline')
    ap.add_argument('--validation-report', help='Require a final passed:true report; abort promptly on a recorded validation error')
    ap.add_argument('argv',nargs=argparse.REMAINDER);a=ap.parse_args()
    allowed=set(a.allowed_uuids.split(','))
    if not allowed or not all(x.startswith('GPU-') for x in allowed):raise ValueError('Explicit UUID allowlist required')
    argv=a.argv[1:] if a.argv[:1]==['--'] else a.argv
    if not argv:raise ValueError('Command required')
    baseline,baseline_proof=load_baseline(a.gpu_enumeration_baseline)
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    assert ctypes.CDLL(None).prctl(36,1,0,0,0)==0
    result={'argv':argv,'allowed_task_gpu_uuids':sorted(allowed),'started_unix':time.time(),
            'driver_enumeration_baseline':baseline_proof,'samples':[]}
    process=None;fault=None
    try:
        with (out/'stdout.log').open('wb') as stdout,(out/'stderr.log').open('wb') as stderr:
            process=subprocess.Popen(argv,stdout=stdout,stderr=stderr,start_new_session=True)
            result['pid']=process.pid
            start=time.monotonic()
            while process.poll() is None:
                if a.validation_report and Path(a.validation_report).is_file():
                    validation = json.loads(Path(a.validation_report).read_text())
                    if validation.get('passed') is False and validation.get('error'):
                        raise RuntimeError('Native validation reported failure: '+str(validation['error']))
                if time.monotonic()-start>a.timeout:raise TimeoutError('Validation wall timeout')
                owned=children()
                xml=subprocess.check_output(['nvidia-smi','-q','-x'],timeout=15,text=True)
                allocations=[]
                for gpu in ET.fromstring(xml).findall('gpu'):
                    for entry in gpu.findall('./processes/process_info'):
                        pid=int(entry.findtext('pid','-1'))
                        if pid in owned:
                            allocations.append({'pid':pid,'gpu_uuid':gpu.findtext('uuid'),
                                'pci':gpu.get('id'),'type':entry.findtext('type'),
                                'memory':entry.findtext('used_memory')})
                allocations,forbidden=classify_allocations(allocations,allowed,baseline)
                if allocations:
                    result['samples'].append({'unix':time.time(),'allocations':allocations})
                live={'unix':time.time(),'elapsed_s':time.monotonic()-start,'owned_pids':sorted(owned),'allocations':allocations}
                (out/'gpu-live.json').write_text(json.dumps(live,indent=2)+'\n')
                if forbidden:raise RuntimeError('Owned process allocated outside the task/baseline policy: '+str(forbidden))
                time.sleep(.5)
            result['returncode']=process.returncode
            if a.validation_report:
                validation = json.loads(Path(a.validation_report).read_text())
                if validation.get('passed') is not True:
                    raise RuntimeError('Native validation has no passed:true report')
    except BaseException as error:
        fault={'type':type(error).__name__,'message':str(error)}
    finally:
        if children():terminate_owned()
        cleanup_errors=[]
        if process is not None:
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cleanup_errors.append({'pid':process.pid,'message':'Known validation process failed to exit'})
            result['returncode']=process.returncode
        known=() if process is None else (process,)
        result['reaped_exited_children']=[]
        if all(p.returncode is not None for p in known):
            try:result['reaped_exited_children']=reap_exited_children(known_processes=known)
            except Exception as error:
                cleanup_errors.append({'type':type(error).__name__,'message':str(error)})
        result['remaining_owned']=children()
        result['cleanup_errors']=cleanup_errors
        if result['remaining_owned'] or cleanup_errors:
            fault=fault or {'type':'CleanupError','message':'Owned validation descendants were not fully cleaned'}
        result.update(finished_unix=time.time(),error=fault,
            observed_gpu_uuids=sorted({a['gpu_uuid'] for s in result['samples'] for a in s['allocations']}),
            task_gpu_uuids=sorted({a['gpu_uuid'] for s in result['samples'] for a in s['allocations'] if a['classification']=='task_device'}))
        (out/'gpu-proof.json').write_text(json.dumps(result,indent=2)+'\n')
        summary={k:v for k,v in result.items() if k not in ('samples','argv')}
        summary['command']=argv[:argv.index('-c')+1]+['<inline source archived>'] if '-c' in argv else argv
        print(json.dumps(summary,indent=2),flush=True)
        print((out/'stdout.log').read_text(errors='replace')[-12000:],flush=True)
        print((out/'stderr.log').read_text(errors='replace')[-12000:],flush=True)
    if fault or result.get('returncode')!=0:raise SystemExit(1)


if __name__=='__main__':main()
