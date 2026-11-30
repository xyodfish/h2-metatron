"""Opt-in contact privilege, prediction, physical cost and checkpoint migration.

C[...,feet,6] = support, load[N], mean ground vx/vy[m/s], velocity
spread[m/s], normal spin[rad/s]. A transition has four5ms summaries.
Only C_t is an input; C_{t+1} is a supervised target. No actor input changes.
"""
from dataclasses import dataclass, asdict
import copy
import math
import torch
from torch import nn
from .rotations import yaw_mat, mat_to_6d

CONTACT_FEATURE_DIM = 13
CONTACT_SHAPE = (4,2,6)


@dataclass(frozen=True)
class ContactConfig:
    version: str = 'privileged-contact-v1'
    loss_weight: float = 1.
    learning_rate: float = 3e-4
    validation_interval: int = 100
    validation_batch: int = 512
    calibration_iters: int = 500
    precision: float = .99
    recall: float = .99
    support_probability_rmse: float = .05
    speed_rmse: float = .02
    state_position_rmse: float = .02
    state_orientation_rmse: float = .05
    state_velocity_rmse: float = .1
    state_angular_velocity_rmse: float = .2
    state_joint_position_rmse: float = .05
    state_joint_velocity_rmse: float = .5
    velocity_rmse: float = .02
    slow_velocity_rmse: float = .005
    slow_speed_rmse: float = .005
    spin_rmse: float = .02
    load_relative_rmse: float = .1
    minimum_samples: int = 32
    direction_agreement: float = .95
    direction_samples: int = 64

    def __post_init__(self):
        if self.version!='privileged-contact-v1':raise ValueError('Unknown contact model version')
        for k,v in asdict(self).items():
            if k=='version':continue
            if not math.isfinite(v) or v<=0:raise ValueError('Invalid contact setting: '+k)
        for k in ('precision','recall','direction_agreement'):
            if getattr(self,k)>1:raise ValueError('Invalid contact probability threshold')
        for k in ('validation_interval','validation_batch','calibration_iters','minimum_samples','direction_samples'):
            if not isinstance(getattr(self,k),int):raise ValueError('Contact counts must be integers')


def summarize_contacts(c):
    n=c['support'].shape[0];g=c['group'];weight=c['normal_force']
    load=weight.new_zeros(n*2).scatter_add_(0,g,weight).clamp(min=1e-12)
    def avg(x):
        y=x.new_zeros(n*2,x.shape[-1])
        y.scatter_add_(0,g[:,None].expand_as(x),weight[:,None]*x)
        return (y/load[:,None]).reshape(n,2,-1)
    velocity=c['velocity_plane'][:,:2];mean=avg(velocity)
    variance=(avg(velocity.square().sum(-1,keepdim=True))-mean.square().sum(-1,keepdim=True)).clamp(min=0)
    x=torch.cat((c['support'][...,None].float(),c['normal_load'][...,None],mean,
                 variance.sqrt(),avg(c['angular_plane'][:,2:3])),dim=-1)
    return x*c['support'][...,None]


def contact_features(c,valid,R):
    c=torch.where((valid>0).unsqueeze(-1),c,torch.zeros_like(c))
    Ht=yaw_mat(R)[...,:2,:2].transpose(-1,-2)
    xy=(Ht.unsqueeze(-3)@c[...,2:4,None]).squeeze(-1)
    local=torch.cat((c[...,:2],xy,c[...,4:]),-1)
    scale=c.new_tensor([1.,300.,.1,.1,.03,.3])
    return torch.cat(((local/scale).flatten(-2),valid),-1)


def contact_cost(c, slip_weight, spin_weight, *, deadzone=0., speed_scale=.1,
                 normalize_by_contact_count=False):
    # Semi-gradient through slip velocity, not the support classifier: reducing
    # predicted support alone must not directly improve the actor objective.
    support=c[...,0].detach()
    speed_sq=c[...,2:4].square().sum(-1)+c[...,4].square()
    if deadzone:
        speed = torch.sqrt(speed_sq + 1e-12)
        slip = (torch.relu(speed-deadzone)/speed_scale).square()
    else:
        slip = -torch.expm1(-speed_sq/speed_scale**2)

    cost=slip_weight*slip+spin_weight*(-torch.expm1(-c[...,5].square()/.3**2))
    weighted = support*cost
    if normalize_by_contact_count:
        return weighted.sum(dim=(-1,-2))/support.sum(dim=(-1,-2)).clamp(min=1.)

    return weighted.mean(dim=(-1,-2))


def stance_anchor_drift(site_xy, contacts, anchor_xy, was_in_contact, *, deadzone=.02,
                        distance_scale=.05, max_normalized_drift=3.):
    """Advance two touchdown anchors and return the mature GMT normalized cost."""
    if site_xy.shape[-2:] != (2, 2) or anchor_xy.shape != site_xy.shape:
        raise ValueError('Stance anchors require [...,2 feet,2 XY] tensors')
    if was_in_contact.shape != site_xy.shape[:-1] or contacts.shape[-3:] != CONTACT_SHAPE:
        raise ValueError('Stance anchor contact state shape mismatch')
    if deadzone < 0 or distance_scale <= 0 or max_normalized_drift <= 0:
        raise ValueError('Invalid stance anchor scaling')

    in_contact = contacts[..., -1, :, 0].detach() > .5
    first_contact = in_contact & ~was_in_contact
    updated_anchor = torch.where(first_contact.unsqueeze(-1), site_xy, anchor_xy)
    drift = torch.linalg.vector_norm(site_xy-updated_anchor, dim=-1)
    normalized = torch.clamp(
        torch.relu(drift-deadzone)/distance_scale,
        max=max_normalized_drift,
    )
    active = in_contact.to(site_xy.dtype)
    cost = (normalized.square()*active).sum(-1)/active.sum(-1).clamp(min=1.)
    return cost, drift, updated_anchor, in_contact


class ContactPredictor(nn.Module):
    """Outputs heading-local vx/vy; use predict_contacts for ground-frame C."""
    def __init__(self,input_dim,hidden=(512,512,256)):
        super().__init__()
        layers=[];width=input_dim
        for h in hidden:layers.extend((nn.Linear(width,h),nn.LayerNorm(h),nn.SiLU()));width=h
        layers.append(nn.Linear(width,48));self.net=nn.Sequential(*layers)

    def forward(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            y=self.net(x.float()).reshape(*x.shape[:-1],4,2,6)
        return torch.cat((y[...,:1].sigmoid(),nn.functional.softplus(y[...,1:2])*300.,
                          y[...,2:4]*.1,nn.functional.softplus(y[...,4:5])*.03,y[...,5:6]*.3),-1)


def contact_inputs(wm,kin,S,a,xi,c,valid):
    bp,bR,bv,bw=kin.forward(*S)
    from .robot_contract import FOOT_BODY_NAMES

    feet=[kin.tracked_idx.index(kin.body_names.index(name)) for name in FOOT_BODY_NAMES]
    Ht=yaw_mat(S[1]).transpose(-1,-2).unsqueeze(-3)
    anchor=torch.cat((S[0][...,:2],torch.zeros_like(S[0][...,2:3])),-1)
    fp=(Ht@(bp[...,feet,:]-anchor.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    fv=(Ht@bv[...,feet,:,None]).squeeze(-1);fw=(Ht@bw[...,feet,:,None]).squeeze(-1)
    foot=torch.cat((fp,mat_to_6d(Ht@bR[...,feet,:,:]),fv*.2,fw*.2),-1).flatten(-2)
    return torch.cat((wm.in_norm(wm.inputs(S,a,xi,c,valid)),foot),-1)


def to_ground_contacts(local,R):
    H=yaw_mat(R)[...,:2,:2]
    xy=(H[...,None,None,:,:]@local[...,2:4,None]).squeeze(-1)
    return torch.cat((local[...,:2],xy,local[...,4:]),-1)


def predict_contacts(head,wm,kin,S,a,xi,c,valid):
    return to_ground_contacts(head(contact_inputs(wm,kin,S,a,xi,c,valid)),S[1])


def joint_rollout(wm,head,kin,S,actions,xi,contacts,valid,mask=None):
    """Open-loop recorded inputs, never advancing rows after termination."""
    from .randomization import normalize_xi
    states=[];predictions=[]
    for j in range(actions.shape[1]):
        ids = (torch.arange(actions.shape[0],device=actions.device) if mask is None
               else mask[:,j].bool().nonzero().flatten())
        next_state = tuple(value.detach().clone() for value in S)
        if ids.numel():
            current = tuple(value[ids] for value in S)
            xn=normalize_xi(xi[ids,j]);a=actions[ids,j]
            active_pred=predict_contacts(head,wm,kin,current,a,xn,contacts[ids],valid[ids])
            prediction=wm.step(current,a,xn,contacts[ids],valid[ids])
            pred=active_pred.new_zeros((actions.shape[0],*active_pred.shape[1:])).index_copy(0,ids,active_pred)
            next_state=tuple(base.index_copy(0,ids,value) for base,value in zip(next_state,prediction))
        else:
            # Every replay window starts with a valid transition.
            pred=predictions[-1].detach()
        S=next_state
        contacts=pred[:,-1];valid=torch.ones_like(valid)
        states.append(S);predictions.append(pred)
    return tuple(torch.stack([s[i] for s in states],1) for i in range(len(S))),torch.stack(predictions,1)


def contact_loss(pred,truth,mask,previous=None,valid=None,stratified=False):
    active=mask[...,None,None].expand_as(truth[...,0]);loaded=truth[...,0]*active
    air=(1-truth[...,0])*active
    bce=nn.functional.binary_cross_entropy(pred[...,0].clamp(1e-6,1-1e-6),truth[...,0],reduction='none')
    classification=.5*((bce*loaded).sum()/loaded.sum().clamp(min=1)+(bce*air).sum()/air.sum().clamp(min=1))
    slow=(truth[...,2:4].square().sum(-1)+truth[...,4].square())<.05**2
    weight=loaded*(1+3*slow.float())
    error=((pred[...,2:]-truth[...,2:])/pred.new_tensor([.05,.05,.02,.3])).square().mean(-1)
    force=((pred[...,1]-truth[...,1])/300.).square()
    base=(classification+(error*weight).sum()/weight.sum().clamp(min=1)
          +.1*(force*active).sum()/active.sum().clamp(min=1))
    if not stratified:
        return base
    if previous is None or valid is None or truth.ndim != 5:
        raise ValueError('Stratified contact loss requires window targets and causal contact inputs')

    loaded_bool=(truth[...,0]>.5)&active.bool()
    transition=torch.zeros_like(loaded_bool)
    transition[:,0]=contact_strata(previous,valid,truth[:,0])['transition']
    reset=torch.zeros_like(loaded_bool)
    reset[:,0]=(valid[:,0]<.5)[:,None,None].expand_as(reset[:,0])
    speed=(truth[...,2:4].square().sum(-1)+truth[...,4].square()).sqrt()
    fast=loaded_bool&(speed>.2)
    velocity_error=((pred[...,2:5]-truth[...,2:5])
                    / pred.new_tensor([.05,.05,.02])).square().mean(-1)

    def balanced_support(category):
        positive=category&loaded_bool
        negative=category&~loaded_bool&active.bool()
        positive=positive.to(bce.dtype);negative=negative.to(bce.dtype)
        positive_count=positive.sum();negative_count=negative.sum()
        positive_loss=(bce*positive).sum()/positive_count.clamp(min=1)
        negative_loss=(bce*negative).sum()/negative_count.clamp(min=1)
        present=(positive_count>0).to(bce.dtype)+(negative_count>0).to(bce.dtype)
        return (positive_loss+negative_loss)/present.clamp(min=1)

    def loaded_velocity(category):
        selected=(category&loaded_bool).to(velocity_error.dtype)
        return (velocity_error*selected).sum()/selected.sum().clamp(min=1)

    targeted=pred.new_zeros(())
    for category in (transition,reset,fast):
        targeted=targeted+.5*(balanced_support(category)+loaded_velocity(category))

    return base+targeted


def contact_strata(previous,valid,truth):
    before=torch.cat((previous.unsqueeze(-3)[...,0],truth[...,:-1,:,0]),dim=-2)
    known=torch.ones_like(before,dtype=torch.bool);known[...,0,:]=(valid>.5).expand_as(known[...,0,:])
    changed=(truth[...,0]>.5)!=(before>.5)
    return {'transition':known&changed,'steady':known&~changed,'reset_unknown':~known}


def contact_metrics(pred,truth,cfg,require_air=True):
    if not bool(torch.isfinite(pred).all() and torch.isfinite(truth).all()):return {'passed':False,'finite':False}
    loaded=truth[...,0]>.5;detected=pred[...,0]>.5;air=~loaded
    tp=int((loaded&detected).sum());speed=(truth[...,2:4].square().sum(-1)+truth[...,4].square()).sqrt()
    predicted_speed=(pred[...,2:4].square().sum(-1)+pred[...,4].square()).sqrt()
    slow=loaded&(speed<.05)
    def rms(e,m):return float(e[m].mean().sqrt()) if m.any() else None
    r=dict(finite=True,precision=tp/max(int(detected.sum()),1),recall=tp/max(int(loaded.sum()),1),
        false_positive_rate=float((air&detected).sum()/air.sum()) if air.any() else None,
        loaded_count=int(loaded.sum()),air_count=int(air.sum()),slow_count=int(slow.sum()),
        velocity_rmse=rms((pred[...,2:4]-truth[...,2:4]).square().sum(-1),loaded),
        slow_velocity_rmse=rms((pred[...,2:4]-truth[...,2:4]).square().sum(-1),slow),
        speed_rmse=rms((predicted_speed-speed).square(),loaded),
        support_loaded_rmse=rms((pred[...,0]-truth[...,0]).square(),loaded),
        support_air_rmse=rms((pred[...,0]-truth[...,0]).square(),air),
        slow_speed_rmse=rms((predicted_speed-speed).square(),slow),
        load_rmse=rms((pred[...,1]-truth[...,1]).square(),loaded),
        spin_rmse=rms((pred[...,5]-truth[...,5]).square(),loaded),
        fast_misses=int((loaded&~detected&(speed>.2)).sum()),required_air_coverage=require_air)
    r['load_relative_rmse']=r['load_rmse']/max(float(truth[...,1][loaded].mean()),1.) if loaded.any() else None
    if any(isinstance(v,float) and not math.isfinite(v) for v in r.values()):
        return {'passed':False,'finite':False,'reason':'Contact metric overflow'}
    r['coverage_ok']=(r['loaded_count']>=cfg.minimum_samples and r['slow_count']>=cfg.minimum_samples
                      and (not require_air or r['air_count']>=cfg.minimum_samples))
    r['passed']=bool(r['coverage_ok'] and r['precision']>=cfg.precision and r['recall']>=cfg.recall
        and r['support_loaded_rmse']<=cfg.support_probability_rmse
        and (not air.any() or r['support_air_rmse']<=cfg.support_probability_rmse)
        and all(r[k]<=getattr(cfg,k) for k in ('speed_rmse','velocity_rmse','slow_velocity_rmse','slow_speed_rmse','spin_rmse','load_relative_rmse'))
        and r['fast_misses']==0)
    return r


def extend_input_state(state,extra,norm_prefix):
    out={k:v.clone() for k,v in state.items()}
    out['net.0.weight']=nn.functional.pad(out['net.0.weight'],(0,extra))
    for key,fill in (('mean',0.),('var',1.)):
        name=norm_prefix+'.'+key;out[name]=nn.functional.pad(out[name],(0,extra),value=fill)
    return out


def extend_input_optimizer(state,extra):
    out=copy.deepcopy(state);first=out['param_groups'][0]['params'][0]
    for key,value in out['state'].get(first,{}).items():
        if torch.is_tensor(value) and value.ndim==2:out['state'][first][key]=nn.functional.pad(value,(0,extra))
    return out


def migrate_privilege(ck):
    """Return expanded network/Adam states; never mutate the loaded checkpoint."""
    return dict(wm=extend_input_state(ck['wm'],CONTACT_FEATURE_DIM,'in_norm'),
                critic=extend_input_state(ck['critic'],CONTACT_FEATURE_DIM,'norm'),
                opt_wm=extend_input_optimizer(ck['opt_wm'],CONTACT_FEATURE_DIM),
                opt_v=extend_input_optimizer(ck['opt_v'],CONTACT_FEATURE_DIM))
