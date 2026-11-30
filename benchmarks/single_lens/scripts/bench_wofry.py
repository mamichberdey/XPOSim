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

ENGINE='wofry'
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

def prepare(x,y,incident):
    from wofry.propagator.wavefront2D.generic_wavefront import GenericWavefront2D
    from wofry.propagator.propagator import PropagationManager,PropagationElements,PropagationParameters
    from wofryimpl.propagator.propagators2D.fresnel_zoom_xy import FresnelZoomXY2D
    from wofryimpl.beamline.optical_elements.refractors.lens import WOLens
    from wofryimpl.beamline.optical_elements.ideal_elements.screen import WOScreen
    from syned.beamline.beamline_element import BeamlineElement
    from syned.beamline.element_coordinates import ElementCoordinates
    template=GenericWavefront2D.initialize_wavefront_from_arrays(
        x_array=x,y_array=y,z_array=incident.T.copy(),wavelength=P['wavelength'])
    lens=WOLens.create_from_keywords(name='One parabolic lens',number_of_curved_surfaces=2,
        two_d_lens=0,surface_shape=0,wall_thickness=P['d'],material='External',
        refraction_index_delta=P['delta'],att_coefficient=2*K*P['beta'],
        lens_radius=P['R'],n_lenses=1,aperture_shape=0,
        aperture_dimension_h=P['A'],aperture_dimension_v=P['A'],verbose=0)
    seed=PropagationElements()
    seed.add_beamline_element(BeamlineElement(lens,ElementCoordinates(p=PERIOD/2,q=PERIOD/2)))
    scans=[]
    for dz in np.diff(np.r_[0.,Z_VALUES]):
        elements=PropagationElements()
        elements.add_beamline_element(BeamlineElement(WOScreen(),ElementCoordinates(p=float(dz),q=0.)))
        scans.append(elements)
    manager=PropagationManager.Instance();propagator=FresnelZoomXY2D()
    if not manager.has_propagator(propagator.get_handler_name(),dimension=propagator.get_dimension()):
        manager.add_propagator(propagator)
    def propagate(w,elements):
        parameters=PropagationParameters(wavefront=w,propagation_elements=elements)
        parameters.set_additional_parameters('magnification_x',1.)
        parameters.set_additional_parameters('magnification_y',1.)
        return manager.do_propagation(parameters,handler_name=propagator.get_handler_name())
    def calculate():
        work=propagate(template.duplicate(),seed);outputs=[]
        for elements in scans:
            work=propagate(work,elements);outputs.append(work)
        return outputs
    def sync(native=None): pass
    def export(outputs):
        xx,yy=outputs[0].get_coordinate_x(),outputs[0].get_coordinate_y()
        if any(not np.array_equal(w.get_coordinate_x(),xx) or not np.array_equal(w.get_coordinate_y(),yy) for w in outputs):
            raise RuntimeError('WOFRY changed the output mesh between planes.')
        return np.stack([w.get_complex_amplitude().T for w in outputs]),xx,yy
    return calculate,sync,export,dict(device='CPU',api='WOLens + PropagationManager + FresnelZoomXY2D',
        lenslets_per_native_object=1,lenslet_count=1,material='External',
        scan='native sequential drifts and screens',
        versions={p:version(p) for p in ('wofry','wofryimpl','oasys-barc4ro')})

def main():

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
