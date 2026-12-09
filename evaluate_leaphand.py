"""Evaluate saved TRO grasps with the repository's native Isaac Gym protocol."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def worker(input_path, output_path, outer_fraction=None, inner_fraction=None):
    # Isaac Gym must initialize before torch is imported.
    from validation.isaac_validator import IsaacValidator
    from utils.hand_model import create_hand_model
    from utils.controller import get_controller_fractions
    import torch
    torch.set_num_threads(4)
    default_outer,default_inner=get_controller_fractions('leaphand')
    outer_fraction=default_outer if outer_fraction is None else outer_fraction
    inner_fraction=default_inner if inner_fraction is None else inner_fraction
    data = torch.load(input_path, map_location='cpu', weights_only=False)
    q = data['predict_q']
    assert torch.isfinite(q).all()
    hand = create_hand_model('leaphand', torch.device('cpu'))
    robot_urdf = ROOT/'data/data_urdf/robot/leaphand/leap_hand_right_extended.urdf'
    group, obj = data['object_name'].split('+')
    object_file = f'{group}/{obj}/coacd_decomposed_object_one_link.urdf'
    sim = IsaacValidator('leaphand',hand.get_joint_orders(),len(q),gpu=0,use_gui=False)
    try:
        sim.set_asset(str(ROOT/'data/data_urdf/robot'), str(robot_urdf.relative_to(ROOT/'data/data_urdf/robot')),
                      str(ROOT/'data/data_urdf/object'),object_file)
        sim.create_envs()
        assert sim.gym.get_asset_rigid_body_count(sim.object_asset)==1
        assert sorted(sim.urdf2isaac_order.tolist())==list(range(hand.dof))
        sim.set_actor_pose_dof(q,outer_fraction=outer_fraction,inner_fraction=inner_fraction)
        success, q_isaac = sim.run_sim()
        diagnostics = sim.last_diagnostics
        assert success.shape == (len(q),) and q_isaac.shape == q.shape
        assert torch.isfinite(q_isaac).all()
        assert torch.isfinite(diagnostics['object_displacement_m']).all()
        torch.testing.assert_close(success.cpu(), diagnostics['object_displacement_m']<=0.02)
        data.update(success=success.cpu(),isaac_q=q_isaac.cpu(),
                    controller_fractions=dict(outer=outer_fraction,inner=inner_fraction),**diagnostics)
        temporary = output_path.with_suffix('.tmp')
        torch.save(data, temporary)
        temporary.replace(output_path)
        print(json.dumps(dict(object_name=data['object_name'],successes=int(success.sum()),trials=len(q))),flush=True)
    finally:
        sim.destroy()


def evaluate(run, resume=False, outer_fraction=None, inner_fraction=None):
    import torch
    from utils.controller import get_controller_fractions
    default_outer,default_inner=get_controller_fractions('leaphand')
    outer_fraction=default_outer if outer_fraction is None else outer_fraction
    inner_fraction=default_inner if inner_fraction is None else inner_fraction
    fractions=dict(outer=outer_fraction,inner=inner_fraction)
    assert all(0<=value<=1 for value in fractions.values())
    generated = run/'generated'
    manifest = json.loads((generated/'generation_summary.json').read_text())
    evaluated = run/'evaluated'
    evaluated.mkdir(exist_ok=True)
    rows, vis = [], []
    start = time.perf_counter()
    for name in manifest['objects']:
        target = evaluated/f'{name}.pt'
        if target.exists():
            assert resume, f'Already evaluated: {target}'
        else:
            with (evaluated/f'{name}.log').open('w') as log:
                subprocess.run([sys.executable, str(Path(__file__)), '--worker',
                                '--input',str(generated/f'{name}.pt'),'--output',str(target),
                                '--outer-fraction',str(outer_fraction),'--inner-fraction',str(inner_fraction)],
                               cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,
                               check=True,timeout=180)
        data = torch.load(target,map_location='cpu',weights_only=False)
        assert data.get('controller_fractions',dict(outer=.25,inner=.15))==fractions, 'Saved controller fractions differ'
        source = torch.load(generated/f'{name}.pt',map_location='cpu',weights_only=False)
        assert data['object_name']==source['object_name']==name
        for field in ('predict_q','initial_q','object_pc'):
            assert torch.equal(data[field],source[field]), f'Mismatched saved input: {name}/{field}'
        assert torch.isfinite(data['isaac_q']).all() and torch.isfinite(data['object_displacement_m']).all()
        assert torch.equal(data['success'],data['object_displacement_m']<=0.02)
        n = len(data['success'])
        assert n==manifest['samples_per_object']
        row=dict(object_name=name,successes=int(data['success'].sum()),trials=n,
                 success_rate=float(data['success'].float().mean()),
                 mean_final_displacement_m=float(data['object_displacement_m'].mean()),
                 mean_ik_link_error_m=float(data['ik_mean_link_error_m'].mean()))
        rows.append(row);vis.append(data)
        print(json.dumps(row),flush=True)
        (run/'evaluation_progress.json').write_text(json.dumps(rows,indent=2)+'\n')
    n=sum(r['trials'] for r in rows); k=sum(r['successes'] for r in rows)
    assert n==manifest['total_grasps']
    p=k/n; z=1.959963984540054; den=1+z*z/n
    center=(p+z*z/(2*n))/den; radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    result=dict(checkpoint=manifest['checkpoint'],checkpoint_sha256=manifest['checkpoint_sha256'],
                successes=k,trials=n,success_rate=p,pooled_binomial_wilson_95=[center-radius,center+radius],
                per_object=rows,simulation_seconds=time.perf_counter()-start,
                protocol=dict(simulator='Isaac Gym Preview 4 / PhysX GPU',gpu=torch.cuda.get_device_name(0),
                              criterion='final object displacement <= 0.02 m after six sequential directional force tests',
                              gravity=[0,0,0],dt=0.01,substeps=2,grasp_steps=100,
                              force_steps_per_direction=100,force_order=['+x','+y','+z','-x','-y','-z'],
                              force_magnitude='0.5 * object mass (N)',hand_friction=3.0,object_friction=3.0,
                              object_density=500,position_iterations=8,velocity_iterations=0,
                              contact_offset=0.01,rest_offset=0.0,drive_stiffness=1000,drive_damping=200,
                              native_controller=True,
                              controller_fractions=fractions,tabletop_lift_test=False))
    (run/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    with (run/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    torch.save(vis,run/'vis.pt')
    print('EVALUATION_COMPLETE '+json.dumps(dict(successes=k,trials=n,success_rate=p)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='evaluations/leaphand')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Reuse completed objects after checking their saved inputs.')
    parser.add_argument('--input')
    parser.add_argument('--output')
    parser.add_argument('--outer-fraction',type=float)
    parser.add_argument('--inner-fraction',type=float)
    args=parser.parse_args()
    if args.worker:worker(Path(args.input),Path(args.output),args.outer_fraction,args.inner_fraction)
    else:evaluate(ROOT/args.run,args.resume,args.outer_fraction,args.inner_fraction)
