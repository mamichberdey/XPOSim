"""Standalone CRL benchmark. Run with Python from the matching environment."""
if __name__=='__main__': print('Benchmark v5: one lens, nine fields. Process started.',flush=True)
import os
THREADS=min(12,os.cpu_count() or 1)
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]=str(THREADS)
import copy,ctypes,hashlib,json,platform,subprocess,sys,traceback,gc
from datetime import datetime,timezone
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
from time import perf_counter
if __name__=='__main__': print('Importing NumPy...',flush=True)
import numpy as np
if __name__=='__main__': print('NumPy ready.',flush=True)

ENGINE='srw_gpu'
P=dict(wavelength=1e-10,delta=3.35e-6,beta=3.7e-8,R=6.25e-6,A=50e-6,
       d=2e-6,N=1,window=65.536e-6,w=8e-6,z0=15.,x0=.31e-6,y0=-.23e-6,
       tx=1.2e-6,ty=-.8e-6)
CFG=dict(protocol='single-lens-nine-fields-5',powers=list(range(8,23)),warmups=2,repeats=5,
         tolerance=1e-3,min_samples_fwhm=8,threads=THREADS,plane_count=9,
         output_mesh='native coordinates recorded; sample counts fixed',
         timer='one lens calculation + nine-plane scan + GPU barrier + all complex fields on CPU')
K=2*np.pi/P['wavelength']; PERIOD=P['d']+P['A']**2/(4*P['R'])

def reference(z=None):
    # Analytical validation only; never substituted for a timed library result.
    a=1/P['w']**2-1j*K/(2*P['z0'])
    bx=2*P['x0']/P['w']**2+1j*K*P['tx']
    by=2*P['y0']/P['w']**2+1j*K*P['ty']
    amp=complex(np.exp(-(P['x0']**2+P['y0']**2)/P['w']**2))
    def drift(length):
        nonlocal a,bx,by,amp
        den=1+2j*length*a/K
        amp*=np.exp(1j*length*(bx*bx+by*by)/(2*K*den))/den
        a,bx,by=a/den,bx/den,by/den
    drift(PERIOD/2)
    for i in range(P['N']):
        a+=K*(P['beta']+1j*P['delta'])/P['R']
        amp*=np.exp(-K*(P['beta']+1j*P['delta'])*P['d'])
        if i<P['N']-1: drift(PERIOD)
    drift(PERIOD/2)
    if z is not None: drift(z)
    return a,bx,by,amp

a_exit=reference()[0]
FOCUS=float(K*a_exit.imag/(2*abs(a_exit)**2))
ZR_FOCUS=float(K/(2*reference(FOCUS)[0].real))
Z_VALUES=FOCUS+np.linspace(-.75,.75,9)*ZR_FOCUS

def inputs(power):
    nx,ny=2**((power+1)//2),2**(power//2)
    x=(np.arange(nx)-(nx-1)/2)*P['window']/nx
    y=(np.arange(ny)-(ny-1)/2)*P['window']/ny
    r2=x[None,:]**2+y[:,None]**2
    field=np.exp(-((x[None,:]-P['x0'])**2+(y[:,None]-P['y0'])**2)/P['w']**2
                 +1j*K*(r2/(2*P['z0'])+P['tx']*x[None,:]+P['ty']*y[:,None]))
    return x,y,field

def plane_accuracy(field,x,y,wanted_x,wanted_y,z):
    e=np.asarray(field,dtype=np.complex128)
    if e.shape!=(len(y),len(x)) or not np.isfinite(e).all():
        raise RuntimeError('Invalid field shape or non-finite values.')
    a,bx,by,amp=reference(z)
    ref=amp*np.exp(-a*(x[None,:]**2+y[:,None]**2)+bx*x[None,:]+by*y[:,None])
    actual,expected=abs(e)**2,abs(ref)**2
    phase=float(np.angle(np.vdot(ref,e)))
    error_e=float(np.linalg.norm(e*np.exp(-1j*phase)-ref)/np.linalg.norm(ref))
    error_i=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
    dx,dy=float(x[1]-x[0]),float(y[1]-y[0])
    power_ref=float(abs(amp)**2*np.exp((bx.real**2+by.real**2)/(2*a.real))*np.pi/(2*a.real))
    power_error=float(abs(actual.sum()*dx*dy/power_ref-1))
    window_error=float(abs(expected.sum()*dx*dy/power_ref-1))
    fwhm=float(np.sqrt(2*np.log(2)/a.real))
    mesh_error=float(max(abs(x-wanted_x).max()/dx,abs(y-wanted_y).max()/dy))
    passed=bool(max(error_e,error_i,power_error,window_error)<CFG['tolerance']
                and min(fwhm/dx,fwhm/dy)>=CFG['min_samples_fwhm'])
    return dict(accuracy_passed=passed,intensity_l2=error_i,field_l2_phase_aligned=error_e,
        field_l2_raw=float(np.linalg.norm(e-ref)/np.linalg.norm(ref)),removed_phase=phase,
        power_relative_error=power_error,reference_window_error=window_error,
        reference_fwhm_m=fwhm,samples_per_fwhm=[fwhm/dx,fwhm/dy],mesh_error_pixels=mesh_error,
        output_mesh=dict(nx=len(x),ny=len(y),x_min_m=float(x[0]),x_max_m=float(x[-1]),
                         y_min_m=float(y[0]),y_max_m=float(y[-1])))

def accuracy(stack,x,y,wanted_x,wanted_y):
    xx=np.asarray(x);yy=np.asarray(y)
    if stack.shape!=(len(Z_VALUES),yy.shape[-1],xx.shape[-1]):
        raise RuntimeError('Expected all nine complex fields on the requested grid.')
    rows=[dict(z_m=float(z),**plane_accuracy(stack[i],xx if xx.ndim==1 else xx[i],
               yy if yy.ndim==1 else yy[i],wanted_x,wanted_y,z))
          for i,z in enumerate(Z_VALUES)]
    return dict(accuracy_passed=all(r['accuracy_passed'] for r in rows),planes=rows,
        intensity_l2=max(r['intensity_l2'] for r in rows),
        field_l2_phase_aligned=max(r['field_l2_phase_aligned'] for r in rows),
        power_relative_error=max(r['power_relative_error'] for r in rows))


def environment():
    packages={}
    for package in ('numpy','scipy','XPOSim','torch','srwpy','wofry','wofryimpl'):
        try: packages[package]=version(package)
        except PackageNotFoundError: pass
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                  if s.startswith('model name')),cpu)
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,power.limit',
                            '--format=csv'],capture_output=True,text=True,timeout=10).stdout.strip()
    except Exception as exc: gpu=str(exc)
    return dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                cpu=cpu,logical_cpus=os.cpu_count(),packages=packages,gpu=gpu)

def cuda_driver():
    for name in ('libcuda.so.1','/usr/lib/wsl/lib/libcuda.so.1'):
        try: return ctypes.CDLL(name)
        except OSError: pass
    raise RuntimeError('CUDA driver unavailable in WSL.')

def prepare(x,y,incident):
    from srwpy import srwlib as s
    gpu=1
    module=Path(s.srwl.__file__).resolve()
    module_hash=hashlib.sha256(module.read_bytes()).hexdigest()
    cert_file=Path.home()/'srw_gpu_check.json'
    if cert_file.exists():
        cert=json.loads(cert_file.read_text())
        if cert.get('passed') and cert['module_sha256']!=module_hash:
            raise RuntimeError('Run both SRW scripts in the verified srw-gpu environment.')
    driver=cuda_driver() if gpu else None
    nx,ny=len(x),len(y)
    w=s.SRWLWfr();w.allocate(1,nx,ny,_typeE='f')
    energy=1.2398419843320026e-6/P['wavelength']
    w.mesh.eStart=w.mesh.eFin=energy
    w.mesh.xStart,w.mesh.xFin=float(x[0]),float(x[-1])
    w.mesh.yStart,w.mesh.yFin=float(y[0]),float(y[-1])
    w.unitElFld=0
    np.frombuffer(w.arEx,np.float32).view(np.complex64)[:]=incident.ravel()
    w.Rx=w.Ry=P['z0']  # Known input quadratic phase for native analytical treatment.
    lens=s.srwl_opt_setup_CRL(_foc_plane=3,_delta=P['delta'],_atten_len=1/(2*K*P['beta']),
        _shape=1,_apert_h=P['A'],_apert_v=P['A'],_r_min=P['R'],_n=1,
        _wall_thick=P['d'],_xc=0.,_yc=0.,_e_start=energy,_e_fin=energy,_nx=nx,_ny=ny)
    optics=[s.SRWLOptD(PERIOD/2)]
    for i in range(P['N']):
        optics.append(lens)
        if i<P['N']-1: optics.append(s.SRWLOptD(PERIOD))
    optics.append(s.SRWLOptD(PERIOD/2))
    # Fixed requested mesh; enable SRW's semi-analytical quadratic-phase treatment.
    params=[0,0,1.,1,0,1.,1.,1.,1.,0,0.,0.]
    beamline=s.SRWLOptC(optics,[params.copy() for _ in optics])
    scan_lines=[s.SRWLOptC([s.SRWLOptD(float(dz))],[params.copy()])
                for dz in np.diff(np.r_[0.,Z_VALUES])]
    def calculate():
        work=copy.deepcopy(w);s.srwl.PropagElecField(work,beamline,None,gpu)
        outputs=[]
        for line in scan_lines:
            s.srwl.PropagElecField(work,line,None,gpu)
            m=work.mesh
            mesh=(m.nx,m.ny,m.xStart,m.xFin,m.yStart,m.yFin)
            field=np.frombuffer(work.arEx,np.float32).view(np.complex64).copy().reshape(m.ny,m.nx)
            outputs.append((field,mesh))
        return outputs
    def sync(native=None):
        if gpu and native is not None and driver.cuCtxSynchronize()!=0:
            raise RuntimeError('CUDA synchronization failed.')
    def export(outputs):
        mesh=outputs[0][1]
        if any(m[:2]!=mesh[:2] for _,m in outputs):
            raise RuntimeError('SRW changed the output sample counts.')
        return np.stack([f for f,_ in outputs]),np.stack([np.linspace(m[2],m[3],m[0]) for _,m in outputs]),np.stack([np.linspace(m[4],m[5],m[1]) for _,m in outputs])
    return calculate,sync,export,dict(device='GPU' if gpu else 'CPU',version=version('srwpy'),
        api='srwl_opt_setup_CRL + SRWLOptD + srwl.PropagElecField',
        lenslets_per_native_object=1,lenslet_count=P['N'],semi_analytical_phase=True,scan='native sequential drifts with field snapshots',
        transmission_mesh=dict(nx=nx,ny=ny,range_x_m=1.1*P['A'],range_y_m=1.1*P['A']),
        module=str(module),module_sha256=module_hash,allocated_polarizations=['Ex','Ey (zero)'])

def gpu_proof(power):
    from srwpy import srwlib as s
    expected_hash=hashlib.sha256(Path(s.srwl.__file__).read_bytes()).hexdigest()
    probes=list((Path.home()/'src').glob('SRW-cuda-*/libsrw_cufft_probe.so'))
    if not probes: raise RuntimeError('Cannot find the cuFFT probe from the GPU setup.')
    probe=max(probes,key=lambda p:p.stat().st_mtime)
    env=os.environ.copy();env['LD_PRELOAD']=str(probe)
    run=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--gpu-proof',str(power),str(probe)],
                       env=env,capture_output=True,text=True,timeout=180)
    lines=[s for s in run.stdout.splitlines() if s.startswith('GPU_PROOF=')]
    if run.returncode or not lines: raise RuntimeError(run.stdout+run.stderr)
    result=json.loads(lines[-1].split('=',1)[1])
    if result['calls']<=0 or result['errors'] or result['module_sha256']!=expected_hash:
        raise RuntimeError('GPU execution was not confirmed: '+str(result))
    return result

def probe_child(power,path):
    probe=ctypes.CDLL(path)
    probe.srw_probe_success.restype=probe.srw_probe_failure.restype=ctypes.c_ulong
    calculate,sync,export,meta=prepare(*inputs(power))
    before=probe.srw_probe_success();native=calculate();sync(native)
    if not np.isfinite(export(native)[0]).all(): raise RuntimeError('Non-finite GPU result.')
    print('GPU_PROOF='+json.dumps(dict(calls=probe.srw_probe_success()-before,
          errors=probe.srw_probe_failure(),module_sha256=meta['module_sha256'])),flush=True)

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--gpu-proof':
        probe_child(int(sys.argv[2]),sys.argv[3]);return
    wall_start=perf_counter()
    if os.environ.get('LD_PRELOAD'): raise RuntimeError('Run the timed benchmark without LD_PRELOAD.')
    dest=Path(__file__).resolve().parent
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target=dest/f'{Path(__file__).stem}_{stamp}.json'
    log=target.with_suffix('.log').open('w',encoding='utf-8',buffering=1)
    def say(message):
        print(message,flush=True);log.write(message+'\n')
    identity=dict(physics=P,protocol=CFG,focus_m=FOCUS,z_values_m=Z_VALUES.tolist())
    result=dict(engine=ENGINE,utc=stamp,**identity,environment={},rows=[],complete=False,
        benchmark_scope='native single-lens objects and nine near-focus complex fields',
        observation_distances_m=Z_VALUES.tolist(),plane_count=len(Z_VALUES),
        physical_model='one centered bi-parabolic lens with entrance and exit half-periods',
        output_json=str(target),output_log=str(target.with_suffix('.log')),
        case_id=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save():
        temp=target.with_suffix('.json.tmp')
        temp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');temp.replace(target)
    save();say(f'{ENGINE}; focus={FOCUS*1000:.6f} mm; output={target}')
    say('Collecting environment information...')
    try:
        result['environment']=environment();save()
        for power in CFG['powers']:
            gc.collect();nx,ny=2**((power+1)//2),2**(power//2)
            row=dict(power=power,nx=nx,ny=ny,points=nx*ny)
            calculate=sync=export=out=field=None
            try:
                say(f'2^{power}: {nx} x {ny}')
                say('  Checking GPU execution outside the timer...')
                row['gpu_proof']=gpu_proof(power)
                x,y,incident=inputs(power)
                say('  Preparing native optical objects...')
                t=perf_counter();calculate,sync,export,meta=prepare(x,y,incident);sync()
                row.update(setup_s=perf_counter()-t,implementation=meta)
                def once():
                    sync();t0=perf_counter();native=calculate();sync(native);t1=perf_counter()
                    host=export(native);t2=perf_counter()
                    return host,dict(compute_s=t1-t0,export_s=t2-t1,total_s=t2-t0)
                for i in range(CFG['warmups']):
                    say(f'  warmup {i+1}/{CFG["warmups"]}')
                    out=None;out,warm=once()
                    if i==0: row['first_call']=warm
                row['cold_setup_and_solution_s']=row['setup_s']+row['first_call']['total_s']
                row['samples']=[]
                for i in range(CFG['repeats']):
                    out=None;out,sample=once();row['samples'].append(sample)
                    say(f'  {i+1}/{CFG["repeats"]}: {sample["total_s"]*1000:.3f} ms')
                field,actual_x,actual_y=out
                say('  Checking nine complex fields against the analytical solution...')
                row.update(dtype=str(field.dtype),**accuracy(field,actual_x,actual_y,x,y))
                values=[r['total_s'] for r in row['samples']]
                row.update(median_s=float(np.median(values)),q25_s=float(np.quantile(values,.25)),
                           q75_s=float(np.quantile(values,.75)),status='ok')
                say(f'  median={row["median_s"]*1000:.3f} ms; epsI={row["intensity_l2"]:.3g}; accuracy={row["accuracy_passed"]}')
            except Exception:
                unsupported=(ENGINE=='wofry' and nx!=ny and 'Factors array has different dimension' in str(sys.exc_info()[1]))
                row.update(status='unsupported' if unsupported else 'error',error=traceback.format_exc())
                say('  Native WOLens does not support this rectangular grid; continuing.' if unsupported else row['error'])
            result['rows'].append(row);save()
            calculate=sync=export=out=field=None
            if row['status']=='error': break
    except KeyboardInterrupt:
        result['interrupted']=True;say('Stopped; completed sizes are saved.')
    finally:
        result['finished']=len(result['rows'])==len(CFG['powers'])
        result['complete']=result['finished'] and all(r['status']=='ok' for r in result['rows'])
        result['benchmark_wall_s']=perf_counter()-wall_start
        result['summary']=dict(grids_ok=sum(r['status']=='ok' for r in result['rows']),
            grids_requested=len(CFG['powers']),saved_measurements=sum(len(r.get('samples',[])) for r in result['rows']),
            accuracy_passed=sum(bool(r.get('accuracy_passed')) for r in result['rows']),
            unsupported_grids=sum(r['status']=='unsupported' for r in result['rows']))
        save();s=result['summary'];status='MEASUREMENTS COMPLETE' if result['complete'] else ('FINISHED WITH UNSUPPORTED GRIDS' if result['finished'] and not any(r['status']=='error' for r in result['rows']) else 'INCOMPLETE')
        say(f'{status}: {s["grids_ok"]}/{s["grids_requested"]} grids; {s["saved_measurements"]} measured scans / {s["saved_measurements"]*len(Z_VALUES)} fields; {result["benchmark_wall_s"]:.1f} s elapsed.')
        say(f'Accuracy passed: {s["accuracy_passed"]} grids; unsupported: {s["unsupported_grids"]}. Send back: {target}')
        say(f'Progress log: {target.with_suffix(".log")}');log.close()
    return result

if __name__=='__main__':
    report=main()
    if report is not None and (not report.get('finished',False) or any(r['status']=='error' for r in report['rows'])): raise SystemExit(1)
