"""Interactive inspection of generated LEAP grasps and their Isaac Gym outcomes."""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
import viser
from utils.hand_model import create_hand_model
from utils.controller import controller

ROOT = Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='evaluations/leaphand')
    parser.add_argument('--compare-run',action='append',default=[])
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8080)
    args=parser.parse_args()
    torch.set_num_threads(2)
    runs={}
    for path in [args.run]+args.compare_run:
        run=ROOT/path
        summary=json.loads((run/'results.json').read_text())
        label=summary.get('label',f"Epoch {Path(summary['checkpoint']).stem}")
        assert label not in runs, f'Duplicate checkpoint: {label}'
        runs[label]=(torch.load(run/'vis.pt',map_location='cpu',weights_only=False),summary)
    first_label=next(iter(runs))
    infos,summary=runs[first_label]
    hand=create_hand_model('leaphand',torch.device('cpu'))
    objects={}
    for run_infos,_ in runs.values():
        for info in run_infos:
            if info['object_name'] not in objects:
                group,name=info['object_name'].split('+')
                objects[info['object_name']]=trimesh.load_mesh(ROOT/f'data/data_urdf/object/{group}/{name}/{name}.stl')
    labels=[f"{x['object_name']} — {int(x['success'].sum())}/{len(x['success'])}" for x in infos]
    server=viser.ViserServer(host=args.host,port=args.port,label='TRO · LEAP Hand · Checkpoint comparison')
    server.scene.set_up_direction('+z')
    server.scene.add_grid('/grid',width=1,height=1,cell_size=0.05,section_size=0.25,
                          position=(0,0,-0.17),shadow_opacity=0.0)
    checkpoint_control=server.gui.add_dropdown('Checkpoint',tuple(runs),initial_value=first_label)
    overview=server.gui.add_markdown('Loading checkpoint…')
    if len(runs)>1:
        server.gui.add_markdown(' | '.join(f"**{label}: {result['success_rate']:.1%}**"
                                          for label,(_,result) in runs.items()))
    object_control=server.gui.add_dropdown('Object',labels,initial_value=labels[0])
    filter_control=server.gui.add_dropdown('Show',('All grasps','Successful only','Failed only'))
    index_control=server.gui.add_slider('Grasp in selection',min=0,max=99,step=1,initial_value=0)
    previous=server.gui.add_button('Previous grasp')
    following=server.gui.add_button('Next grasp')
    stage=server.gui.add_dropdown('Hand pose',('Controller: side by side','Controller: overlay',
        'predict_q','outer_q','inner_q','Controller: closing motion',
        'Predicted grasp','After simulation','Overlay both'),initial_value='Controller: side by side')
    closing=server.gui.add_slider('Outer → inner motion',min=0,max=1,step=.01,initial_value=0)
    show_joint_deltas=server.gui.add_checkbox('Show controller joint angles',initial_value=False)
    controller_info=server.gui.add_markdown('Loading controller fractions…')
    joint_angles=server.gui.add_markdown('')
    joint_angles.visible=False
    show_initial=server.gui.add_checkbox('Show initial hand',initial_value=False)
    show_points=server.gui.add_checkbox('Show object point cloud',initial_value=False)
    show_target=server.gui.add_checkbox('Show diffusion link targets',initial_value=False)
    diffusion_control=server.gui.add_slider('Diffusion snapshot (last = final)',min=0,max=19,step=1,initial_value=19)
    recenter=server.gui.add_button('Center camera')
    status=server.gui.add_markdown('Loading…')
    server.gui.add_markdown('**Physics test:** object displacement ≤ 20 mm after six directional force tests. '
                            'Zero gravity; this is not a tabletop lift test.\n\n'
                            '**Colors:** object pink · predicted hand blue · post-simulation hand green/red · '
                            'diffusion targets purple.\n\nDrag to orbit; scroll to zoom.')
    lock=threading.RLock()
    state={'indices':list(range(100)),'updating':False,'handles':[],'controller_cache':{}}

    def center(client):
        client.camera.position=(0.12,-0.90,0.36) if stage.value=='Controller: side by side' else (0.40,-0.42,0.28)
        client.camera.look_at=(0.0,0.0,0.01)
        client.camera.up_direction=(0.0,0.0,1.0)

    @server.on_client_connect
    def connected(client):
        center(client)

    def add_mesh(name,mesh,color,opacity=1.,position=(0,0,0)):
        handle=server.scene.add_mesh_simple(name,np.asarray(mesh.vertices,dtype=np.float32),
                np.asarray(mesh.faces,dtype=np.uint32),color=color,opacity=opacity,side='double',position=position)
        state['handles'].append(handle)

    def render(_=None,reset=False):
        with lock:
            if state['updating']:return
            state['updating']=True
            try:
                overview.content=(f"## LEAP Hand evaluation\n**{summary['successes']}/{summary['trials']} successful "
                                  f"({summary['success_rate']:.1%})**\n\nTRO {checkpoint_control.value.lower()} "
                                  '· 20 DDIM steps · Pyroki IK')
                if 'controller_selection' in summary:
                    baseline=summary['controller_selection']
                    overview.content+=(f"\n\nOriginal fractions, re-evaluated: "
                                       f"**{baseline['baseline_success_rate']:.1%}** "
                                       f"({baseline['baseline_successes']}/1000).")
                info=infos[labels.index(object_control.value)]
                fractions=summary['protocol'].get('controller_fractions',dict(outer=.25,inner=.15))
                controller_info.content=(
                    f"**Evaluated controller:** outer fraction **{fractions['outer']:g}**, "
                    f"inner fraction **{fractions['inner']:g}**.\n\n"
                    '**Orange: outer_q** — simulator starting pose.\n\n'
                    '**Blue: predict_q** — TRO + IK prediction.\n\n'
                    '**Green: inner_q** — closing position target.\n\n'
                    'Choose **closing motion** and move the slider to inspect the commanded direction. '
                    'This shows joint interpolation, not a physics simulation.')
                indices=list(range(len(info['success'])))
                if filter_control.value=='Successful only':indices=[i for i in indices if bool(info['success'][i])]
                if filter_control.value=='Failed only':indices=[i for i in indices if not bool(info['success'][i])]
                state['indices']=indices
                index_control.max=max(1,len(indices)-1)
                index_control.disabled=len(indices)<2
                index_control.value=0 if reset else min(index_control.value,max(0,len(indices)-1))
                for handle in state['handles']:handle.remove()
                state['handles']=[]
                closing.visible=stage.value=='Controller: closing motion'
                joint_angles.visible=show_joint_deltas.value
                if stage.value!='Controller: side by side':
                    add_mesh('/object',objects[info['object_name']],(239,132,167))
                if not indices:
                    status.content='No grasps match this filter for this object.'
                    return
                i=indices[index_control.value]
                passed=bool(info['success'][i])
                key=(checkpoint_control.value,info['object_name'],i)
                predicted=info['predict_q'][i]
                if key not in state['controller_cache']:
                    with torch.no_grad():
                        outer,inner=controller('leaphand',predicted,outer_fraction=fractions['outer'],
                                               inner_fraction=fractions['inner'])
                    assert torch.isfinite(outer).all() and torch.isfinite(inner).all()
                    torch.testing.assert_close(outer[:6],predicted[:6],rtol=0,atol=0)
                    torch.testing.assert_close(inner[:6],predicted[:6],rtol=0,atol=0)
                    state['controller_cache'][key]=(outer,inner)
                outer,inner=state['controller_cache'][key]
                poses=(('outer_q',outer,(242,171,65)),
                       ('predict_q',predicted,(80,170,245)),
                       ('inner_q',inner,(65,190,115)))
                if stage.value=='Controller: side by side':
                    for j,(label,q,color) in enumerate(poses):
                        offset=((j-1)*.42,0,0)
                        add_mesh(f'/controller/{j}/object',objects[info['object_name']],(239,132,167),position=offset)
                        add_mesh(f'/controller/{j}/hand',hand.get_trimesh_q(q)['visual'],color,position=offset)
                        caption=label
                        if label!='predict_q':caption+=f" ({fractions['outer' if label=='outer_q' else 'inner']:g})"
                        state['handles'].append(server.scene.add_label(f'/controller/{j}/label',caption,
                            position=(offset[0],0,.22)))
                elif stage.value=='Controller: overlay':
                    for j,(_,q,color) in enumerate(poses):
                        add_mesh(f'/controller/{j}/hand',hand.get_trimesh_q(q)['visual'],color,opacity=.45)
                elif stage.value in [p[0] for p in poses]:
                    _,q,color=next(p for p in poses if p[0]==stage.value)
                    add_mesh('/controller/hand',hand.get_trimesh_q(q)['visual'],color)
                elif stage.value=='Controller: closing motion':
                    q=torch.lerp(outer,inner,float(closing.value))
                    add_mesh('/controller/moving',hand.get_trimesh_q(q)['visual'],(65,190,115))
                if show_joint_deltas.value:
                    names=hand.get_joint_orders()
                    rows=['| Joint | predict | outer | inner | inner − outer |',
                          '|---|---:|---:|---:|---:|']
                    for joint in range(16):
                        k=names.index(str(joint))
                        rows.append(f'| {joint} | {predicted[k]:.3f} | {outer[k]:.3f} | '
                                    f'{inner[k]:.3f} | {inner[k]-outer[k]:+.3f} |')
                    joint_angles.content='**Controller joint angles (radians)**\n\n'+'\n'.join(rows)
                if stage.value in ('Predicted grasp','Overlay both'):
                    add_mesh('/hand/predicted',hand.get_trimesh_q(info['predict_q'][i])['visual'],(80,170,245),
                             0.45 if stage.value=='Overlay both' else 1.)
                if stage.value in ('After simulation','Overlay both'):
                    add_mesh('/hand/simulated',hand.get_trimesh_q(info['isaac_q'][i])['visual'],
                             (75,200,120) if passed else (235,90,80))
                if show_initial.value:
                    add_mesh('/hand/initial',hand.get_trimesh_q(info['initial_q'][i])['visual'],(160,160,160),0.25)
                if show_target.value:
                    steps=sorted(info['predict_transform'],reverse=True)
                    t=steps[min(diffusion_control.value,len(steps)-1)]
                    add_mesh('/hand/targets',hand.get_trimesh_se3(info['predict_transform'][t],i),(185,100,220),0.35)
                if show_points.value:
                    state['handles'].append(server.scene.add_point_cloud('/object_points',
                        info['object_pc'][i].numpy(),colors=(250,220,50),point_size=0.002))
                displacement=float(info['object_displacement_m'][i])*1000
                ik_error=float(info['ik_mean_link_error_m'][i])*1000
                status.content=(f"**{'PASS' if passed else 'FAIL'} — original grasp #{i}**\n\n"
                                f"Object: `{info['object_name']}`\n\n"
                                f"Final object displacement: **{displacement:.2f} mm** (limit 20 mm)\n\n"
                                f"Mean IK link error: {ik_error:.2f} mm\n\n"
                                f"Selection: {index_control.value+1}/{len(indices)}")
                print(json.dumps(dict(checkpoint=checkpoint_control.value,object_name=info['object_name'],
                                      grasp=i,success=passed,stage=stage.value)),flush=True)
            finally:
                state['updating']=False

    @checkpoint_control.on_update
    def switch_checkpoint(_):
        nonlocal infos,summary,labels
        with lock:
            old_object=infos[labels.index(object_control.value)]['object_name']
            state['updating']=True
            try:
                infos,summary=runs[checkpoint_control.value]
                labels=[f"{x['object_name']} — {int(x['success'].sum())}/{len(x['success'])}" for x in infos]
                object_control.options=tuple(labels)
                object_control.value=next((label for label,info in zip(labels,infos)
                                           if info['object_name']==old_object),labels[0])
            finally:
                state['updating']=False
            render()

    object_control.on_update(lambda e:render(e,reset=True))
    filter_control.on_update(lambda e:render(e,reset=True))
    @stage.on_update
    def change_stage(event):
        render(event)
        for client in server.get_clients().values():center(client)

    for control in (index_control,closing,show_joint_deltas,show_initial,show_points,show_target,diffusion_control):
        control.on_update(render)
    @previous.on_click
    def prev(_):
        if state['indices']:index_control.value=(index_control.value-1)%len(state['indices'])
    @following.on_click
    def next_(_):
        if state['indices']:index_control.value=(index_control.value+1)%len(state['indices'])
    @recenter.on_click
    def reset_camera(_):
        for client in server.get_clients().values():center(client)
    render()
    print(f'VISER_READY http://{args.host}:{args.port}',flush=True)
    while True:time.sleep(1)


if __name__=='__main__':main()
