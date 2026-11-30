"""Fail-closed contact checks. No optimizer updates in this module.

Recursive prediction uses recorded actions/context (open-loop); physical
probes check local20ms descent, not global closed-loop correctness.
"""
import dataclasses
import gc
import math
import torch
from .contacts import (contact_metrics, contact_strata, contact_cost, predict_contacts,
                       summarize_contacts, joint_rollout)
from .mdp import unflatten_state, clip_actions
from .randomization import normalize_xi, CALIBRATION

CONTACT_GATE_VERSION = 'source-stratified-v2'


class ContactValidationError(RuntimeError):
    pass


def require_finite_summary(summary):
    if not torch.isfinite(summary).all():
        raise ContactValidationError('Nonfinite contact summary in direction probe')
    return summary


def state_metrics(pred, truth, cfg):
    """Physical-unit error limits, independent of learned normalization statistics."""
    from src.algorithms.supermimic.networks import WorldModel
    from .mdp import NUM_J

    count=pred[0].shape[0]
    if not all(torch.isfinite(t).all() for t in (*pred,*truth)):
        return {'passed':False,'finite':False,'count':count}
    if count == 0:
        return {'passed':False,'finite':True,'count':0,'reason':'No state samples'}

    error=WorldModel.state_error(pred,truth)
    fields=(('position',0,3),('orientation',3,6),('velocity',6,9),
            ('angular_velocity',9,12),('joint_position',12,12+NUM_J),
            ('joint_velocity',12+NUM_J,12+2*NUM_J))
    r={'finite':True,'count':count}
    for name,lo,hi in fields:
        # Root errors are vector norms; joint errors are RMS per joint.
        e=error[...,lo:hi].square()
        e=e.mean(-1) if name.startswith('joint') else e.sum(-1)
        r[name+'_rmse']=float(e.mean().sqrt()) if count else None
    if any(isinstance(v,float) and not math.isfinite(v) for v in r.values()):
        return {'passed':False,'finite':False,'count':count,'reason':'State metric overflow'}
    r['passed']=bool(count>=cfg.minimum_samples and all(
        r[name+'_rmse']<=getattr(cfg,'state_'+name+'_rmse') for name,_,_ in fields))
    return r


def _apply_contact_gate(report, cfg, *, require_loaded=True, require_air=True,
                        require_slow=True):
    """Apply only metrics supported by the requested physical stratum."""
    report['full_metric_passed'] = report.get('passed', False)
    report['gate_requirements'] = {
        'loaded': require_loaded,
        'air': require_air,
        'slow_loaded': require_slow,
    }
    if not report.get('finite', False):
        report['passed'] = False
        return report

    coverage = (
        (not require_loaded or report['loaded_count'] >= cfg.minimum_samples)
        and (not require_air or report['air_count'] >= cfg.minimum_samples)
        and (not require_slow or report['slow_count'] >= cfg.minimum_samples)
    )
    within = lambda name, limit: (  # noqa: E731
        report.get(name) is not None and report[name] <= limit
    )
    loaded = (
        not require_loaded
        or report['precision'] >= cfg.precision
        and report['recall'] >= cfg.recall
        and within('support_loaded_rmse',cfg.support_probability_rmse)
        and within('speed_rmse',cfg.speed_rmse)
        and within('velocity_rmse',cfg.velocity_rmse)
        and within('spin_rmse',cfg.spin_rmse)
        and within('load_relative_rmse',cfg.load_relative_rmse)
        and report['fast_misses'] == 0
    )
    air = (
        not require_air
        or within('support_air_rmse',cfg.support_probability_rmse)
    )
    slow = (
        not require_slow
        or within('slow_velocity_rmse',cfg.slow_velocity_rmse)
        and within('slow_speed_rmse',cfg.slow_speed_rmse)
    )
    report['gate_coverage_ok'] = bool(coverage)
    report['passed'] = bool(coverage and loaded and air and slow)
    return report


def _clip_and_group_reports(pred, truth, frames, motion, cfg, states=None,
                            target_states=None, group_require_slow=False):
    """Report sampled clips, while gating only on configured source groups."""
    clips = motion.clip_id[frames]
    per_clip = {}
    for clip_id in torch.unique(clips).tolist():
        mask = clips == clip_id
        target = truth[mask]
        report = contact_metrics(
            pred[mask], target, cfg,
            require_air=bool((target[..., 0] < .5).any()),
        )
        report['sampled_windows'] = int(mask.sum())
        if states is not None:
            report['state'] = state_metrics(
                tuple(value[mask] for value in states),
                tuple(value[mask] for value in target_states),
                cfg,
            )
            report['passed'] = bool(report['passed'] and report['state']['passed'])

        per_clip[motion.names[clip_id]] = report

    per_group = {}
    groups = getattr(motion, 'groups', None)
    if groups is not None:
        group_names = tuple(dict.fromkeys(groups))
        lookup = torch.tensor(
            [group_names.index(group) for group in groups],
            device=clips.device,
        )
        frame_groups = lookup[clips]
        for group_id, group_name in enumerate(group_names):
            mask = frame_groups == group_id
            target = truth[mask]
            report = contact_metrics(
                pred[mask], target, cfg,
                require_air=bool((target[..., 0] < .5).any()),
            )
            _apply_contact_gate(
                report, cfg,
                require_air=bool((target[..., 0] < .5).any()),
                require_slow=group_require_slow,
            )
            report['sampled_windows'] = int(mask.sum())
            if states is not None:
                report['state'] = state_metrics(
                    tuple(value[mask] for value in states),
                    tuple(value[mask] for value in target_states),
                    cfg,
                )
                report['passed'] = bool(report['passed'] and report['state']['passed'])

            per_group[group_name] = report

    return per_clip, per_group


def _stratified_probe_clips(motion, count, device):
    """Choose deterministic direction-probe clips across every source group."""
    groups = getattr(motion, 'groups', None)
    if groups is None:
        return torch.arange(count, device=device) % len(motion.files)

    group_names = tuple(dict.fromkeys(groups))
    selected = []
    base, remainder = divmod(count, len(group_names))
    for group_id, group_name in enumerate(group_names):
        candidates = [index for index, group in enumerate(groups) if group == group_name]
        take = base + (group_id < remainder)
        for offset in range(take):
            selected.append(candidates[offset * len(candidates) // take])

    return torch.tensor(selected, device=device, dtype=torch.long)


@torch.no_grad()
def heldout_report(wm,head,kin,motion,buffer,cfg):
    w=buffer.sample_windows(cfg.validation_batch,1,validation=True)
    S=unflatten_state(w['s'][:,0]);truth=w['contact_targets'][:,0]
    pred=predict_contacts(head,wm,kin,S,w['a'][:,0],normalize_xi(w['xi'][:,0]),w['contacts'][:,0],w['contact_valid'][:,0],w['mask'])
    result={'gate_version':CONTACT_GATE_VERSION,
            'one_step':contact_metrics(pred,truth,cfg),'per_clip':{},'per_group':{},
            'strata':{},'recursive':{}}
    result['per_clip'],result['per_group']=_clip_and_group_reports(
        pred,truth,w['f'][:,0],motion,cfg,group_require_slow=False)
    result['sampled_clip_count']=len(result['per_clip'])
    result['total_clip_count']=len(motion.names)
    result['uncovered_clip_count']=len(motion.names)-len(result['per_clip'])
    for name,mask in contact_strata(w['contacts'][:,0],w['contact_valid'][:,0],truth).items():
        report=contact_metrics(pred[mask],truth[mask],cfg)
        result['strata'][name]=_apply_contact_gate(
            report,cfg,require_slow=name=='steady')
    # Uniform replay undersamples resets. Evaluate unique real held-out resets
    # separately; absent data fails closed instead of silently skipping the group.
    reset=buffer.sample_contact_resets(cfg.validation_batch)
    if len(reset['s']):
        rp=predict_contacts(head,wm,kin,unflatten_state(reset['s']),reset['a'],
            normalize_xi(reset['xi']),reset['contacts'],reset['contact_valid'])
        rt=reset['contact_targets']
        rr=contact_metrics(rp,rt,cfg,require_air=bool((rt[...,0]<.5).any()))
        _apply_contact_gate(rr,cfg,require_slow=False)
        rr['substeps']=[]
        for j in range(4):
            substep=contact_metrics(rp[:,j],rt[:,j],cfg)
            rr['substeps'].append(_apply_contact_gate(
                substep,cfg,
                require_loaded=substep['loaded_count']>=cfg.minimum_samples,
                require_slow=False,
            ))
        rr['passed']=bool(rr['passed'] and all(r['passed'] for r in rr['substeps']))
    else:
        rr={'passed':False,'reason':'No unique held-out reset transitions'}
    rr['unique_transitions']=len(reset['s'])
    rr['passed']=bool(rr['passed'] and len(reset['s'])>=cfg.minimum_samples)
    result['reset']=rr
    for h in (1,8,32):
        w=buffer.sample_windows(cfg.validation_batch,h,validation=True)
        states,prediction=joint_rollout(wm,head,kin,unflatten_state(w['s'][:,0]),w['a'],w['xi'],w['contacts'][:,0],w['contact_valid'][:,0],w['mask'])
        target_states=unflatten_state(w['s1'])
        steps=[]
        # Every imagined step affects the return; an accurate endpoint cannot
        # excuse an inaccurate intermediate contact or state prediction.
        for j in range(h):
            valid=w['mask'][:,j]>.5
            pr=prediction[valid,j];tr=w['contact_targets'][valid,j]
            report=contact_metrics(pr,tr,cfg)
            _apply_contact_gate(report,cfg,require_slow=False)
            report['valid_windows']=int(valid.sum())
            report['state']=state_metrics(tuple(t[valid,j] for t in states),
                                         tuple(t[valid,j] for t in target_states),cfg)
            report['per_clip'],report['per_group']=_clip_and_group_reports(
                pr,tr,w['f'][valid,j],motion,cfg,
                states=tuple(value[valid,j] for value in states),
                target_states=tuple(value[valid,j] for value in target_states),
                group_require_slow=False,
            )
            report['passed']=bool(report['passed'] and report['state']['passed'])
            steps.append(report)
        valid=w['mask']>.5
        per_clip,per_group=_clip_and_group_reports(
            prediction[valid],w['contact_targets'][valid],w['f'][valid],motion,cfg,
            states=tuple(value[valid] for value in states),
            target_states=tuple(value[valid] for value in target_states),
            group_require_slow=False,
        )
        aggregate=contact_metrics(prediction[valid],w['contact_targets'][valid],cfg)
        group_gate = h >= 8
        result['recursive'][str(h)]={
            'passed':bool(all(r['passed'] for r in steps)
                          and aggregate['passed']
                          and (not group_gate
                               or all(r['passed'] for r in per_group.values()))),
            'source_group_hard_gate':group_gate,
            'steps':steps,
            'aggregate':aggregate,
            'per_clip':per_clip,
            'per_group':per_group,
        }
    result['passed']=bool(result['one_step']['passed']
        and all(result['strata'][k]['passed'] for k in ('transition','steady')) and result['reset']['passed']
        and all(x['passed'] for x in result['recursive'].values()))
    result['scope']=('Held-out worlds; source groups are hard gates and sampled clips are diagnostics. '
                     'Every step of1/8/32step free state/contact recursion uses recorded actions/context. '
                     'Not a closed-loop policy guarantee.')
    return result


def verified_descent(pred_minus,pred_plus,pred_base,real_minus,real_plus,real_base,noise):
    finite=torch.isfinite(torch.stack((pred_minus,pred_plus,pred_base,real_minus,real_plus,real_base,noise))).all(0)
    return finite & ((pred_plus-pred_minus < -1e-6) & (real_plus-real_minus < 0)
            & (pred_plus < pred_base-5e-7)
            & (real_plus < real_base-torch.maximum(5*noise,torch.full_like(noise,5e-7))))


def direction_check(wm,head,pi,kin,motion,mdp,dr_cfg,hist_len,goal_frames,cfg,seed=27183):
    """Separate physical worlds, complete Warp-state restore, actual contact cost.

    No simulated contact target is supplied to perturbed predictions. Current
    contact state is held fixed; future targets come from each perturbed run.
    Only resolvable changes above repeated-physics noise count as evidence.
    """
    import warp as wp
    from .env import TrackingSim
    device=next(pi.parameters()).device
    cuda_device=device.index if device.index is not None else 0
    if int(motion.clip_len.min()) < 64:
        return {'passed':False,'reason':'Direction probes require clips at least64frames long'}
    with torch.random.fork_rng(devices=[cuda_device]):
        torch.manual_seed(seed)
        env=TrackingSim(32,motion,mdp,device=str(device),randomization=dr_cfg,contact_labels=True)
        ids=torch.arange(env.N,device=device);clips=_stratified_probe_clips(motion,env.N,device)
        frames=motion.clip_start[clips]+(ids*47)%((motion.clip_len[clips]-60).clamp(min=1))
        env.reset(ids,frames)
        def arrays(obj):
            for field in dataclasses.fields(obj):
                value=getattr(obj,field.name)
                if isinstance(value,wp.array) and value.size:yield value
                elif dataclasses.is_dataclass(value):yield from arrays(value)
        def snapshot():
            return [(v,wp.clone(v)) for v in list(arrays(env.sim.wp_data))+[env.sim.wp_model.actuator_forcerange]]
        def restore(saved):
            for dst,src in saved:wp.copy(dst,src)
        @torch.no_grad()
        def physical(action):
            env.robot.set_joint_position_target(env.default_q+env.xi[:,CALIBRATION]+env.alpha*action)
            env.scene.write_data_to_sim();env.dr.apply_push()
            values=[]
            for _ in range(4):
                env.sim.step();values.append(summarize_contacts(env.contact_reader.read()))
            return require_finite_summary(torch.stack(values,1))
        history=None;records=[]
        def physical_cost(value):
            return contact_cost(
                value, -mdp.cfg.w_foot_slip, -mdp.cfg.w_foot_spin,
                deadzone=mdp.cfg.foot_slip_deadzone,
                speed_scale=mdp.cfg.foot_slip_speed_scale,
                normalize_by_contact_count=mdp.cfg.foot_slip_normalize_by_contact_count,
            )

        for step in range(48):
            with torch.no_grad():
                obs=env.observation();fresh=env.ep_step==0
                history=(obs[:,None].repeat(1,hist_len,1) if history is None else
                         torch.where(fresh[:,None,None],obs[:,None].expand(-1,hist_len,-1),torch.cat((history[:,1:],obs[:,None]),1)))
                a=mdp.policy_action(pi(history,motion.goal(env.f,goal_frames)))
                if not torch.isfinite(a).all():
                    return {'passed':False,'reason':'Nonfinite policy action in direction probe'}
            if step in (11,23,35,47):
                S=env.state();xi=normalize_xi(env.xi);C=env.contacts.clone();valid=env.contact_valid.clone()
                aa=a.detach().clone().requires_grad_(True)
                pred=require_finite_summary(predict_contacts(head,wm,kin,S,aa,xi,C,valid))
                cost=physical_cost(pred)
                grad=torch.autograd.grad(cost.sum(),aa)[0]
                if not torch.isfinite(cost).all() or not torch.isfinite(grad).all():
                    return {'passed':False,'reason':'Nonfinite contact value/gradient in direction probe'}
                direction=-grad/grad.abs().amax(-1,keepdim=True).clamp(min=1e-10)
                saved=snapshot()
                with torch.no_grad():
                    truth=physical(a);base=physical_cost(truth);restore(saved)
                    repeat=physical_cost(physical(a));restore(saved)
                    noise=(base-repeat).abs();predicted=[];actual=[]
                    if not torch.isfinite(noise).all():
                        restore(saved)
                        return {'passed':False,'reason':'Nonfinite repeated physical response'}
                    for sign in (-1,1):
                        trial=clip_actions(a+sign*.005*direction)
                        predicted.append(physical_cost(require_finite_summary(predict_contacts(head,wm,kin,S,trial,xi,C,valid))))
                        actual.append(physical_cost(physical(trial)));restore(saved)
                    if not torch.isfinite(torch.stack(predicted+actual)).all():
                        return {'passed':False,'reason':'Nonfinite perturbed response'}
                    pd=predicted[1]-predicted[0];rd=actual[1]-actual[0]
                    resolved=(pd.abs()>1e-6)&(rd.abs()>torch.maximum(10*noise,torch.full_like(noise,1e-6)))&(valid[:,0]>.5)
                    match=verified_descent(predicted[0],predicted[1],cost,actual[0],actual[1],base,noise)
                    changes=contact_strata(C,valid,truth)['transition'].any(dim=(-1,-2))
                    clipids=motion.clip_id[env.f]
                    for j in range(env.N):
                        records.append(dict(clip=int(clipids[j]),frame=int(env.f[j]),transition=bool(changes[j]),resolved=bool(resolved[j]),
                            agreement=bool(match[j]),predicted_delta=float(pd[j]),actual_delta=float(rd[j]),repeat_noise=float(noise[j])))
                del saved
            with torch.no_grad():env.step(a)
        resolved=[r for r in records if r['resolved']]
        agreement=sum(r['agreement'] for r in resolved)/max(len(resolved),1)
        per_clip={}
        for clip_id in sorted({record['clip'] for record in records}):
            rr=[r for r in resolved if r['clip']==clip_id]
            per_clip[motion.names[clip_id]]={
                'resolved':len(rr),
                'agreement':sum(r['agreement'] for r in rr)/max(len(rr),1),
            }
        per_group={}
        groups=getattr(motion,'groups',None)
        if groups is not None:
            for group_name in dict.fromkeys(groups):
                rr=[r for r in resolved if groups[r['clip']]==group_name]
                per_group[group_name]={
                    'resolved':len(rr),
                    'agreement':sum(r['agreement'] for r in rr)/max(len(rr),1),
                }
        transition=[r for r in resolved if r['transition']]
        passed=(len(resolved)>=cfg.direction_samples and agreement>=cfg.direction_agreement
                and len(transition)>=8 and sum(r['agreement'] for r in transition)/len(transition)>=cfg.direction_agreement
                and all(v['resolved']>=8 and v['agreement']>=cfg.direction_agreement for v in per_group.values()))
        result=dict(passed=bool(passed),resolved=len(resolved),agreement=agreement,
                    transition_resolved=len(transition),per_clip=per_clip,per_group=per_group,records=records,
                    scope='Local20ms action descent, separate seed/worlds. Not a full-horizon gradient guarantee.')
        del env
    gc.collect()
    return result


def validate_contacts(wm,head,pi,kin,motion,mdp,dr_cfg,buffer,hist_len,goal_frames,cfg):
    values=heldout_report(wm,head,kin,motion,buffer,cfg)
    try:
        direction=direction_check(wm,head,pi,kin,motion,mdp,dr_cfg,hist_len,goal_frames,cfg) if values['passed'] else {
            'passed':False,'skipped':'Prediction/coverage checks failed; no direction test claimed'}
    except ContactValidationError as error:
        direction={'passed':False,'reason':str(error)}
    return {'gate_version':CONTACT_GATE_VERSION,
            'passed':bool(values['passed'] and direction['passed']),
            'values':values,'direction':direction}
