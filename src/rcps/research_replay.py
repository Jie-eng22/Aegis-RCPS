"""Exploratory public-only score fitting and hospital-informed selection.

The hospital is not treated as an untouched external validation set.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
from scipy import stats, optimize
from . import survival_core as core
from .feature_spec import features, spline_basis

ROOT = Path(__file__).resolve().parents[2] / 'configs'
def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def load_data():
    fields = ["WT_mm3", "ET_mm3", "NCR_NET_mm3", "TC_mm3", "ED_mm3",
              "WT_bbox_x_mm", "WT_bbox_y_mm", "WT_bbox_z_mm", "time_days", "event"]
    p, h = (pd.read_csv(path, usecols=fields) for path in (args.development, args.institutional))
    if len(p) != 46 or len(h) != 23 or not (p.event.eq(1).all() and h.event.eq(1).all() and h.time_days.nunique()==23):
        raise ValueError("This research replay expects the two final complete-event analysis cohorts.")
    protocol = {"models":2148, "permutation_B":9999, "permutation_seed":2026112620}
    fp,meta=features(p);fh,_=features(h)
    models=json.loads((ROOT/'candidate_menu.json').read_text())
    assert len(models)==protocol['models'] and all('Age' not in m['features'] for m in models)
    return p,h,fp,fh,models,protocol


def design(fp,fh,models):
    zp=[];zh=[];params=[]
    for model in models:
        cols=model['features'];vp=fp[cols].to_numpy(float);vh=fh[cols].to_numpy(float)
        meta={};terms=cols.copy()
        if model['kind']=='spline_single':
            knots=np.quantile(vp[:,0],[.1,.5,.9]);meta['knots']=knots.tolist()
            vp=np.column_stack([vp,spline_basis(vp[:,0],knots)])
            vh=np.column_stack([vh,spline_basis(vh[:,0],knots)])
            terms.append(cols[0]+'_RCS_nonlinear')
        if model['kind']=='interaction_pair':
            mu=vp.mean(0);sd=vp.std(0,ddof=0);ap=(vp-mu)/sd;ah=(vh-mu)/sd
            prod=ap[:,0]*ap[:,1];mu_i=float(prod.mean());sd_i=float(prod.std(ddof=0))
            ap=np.column_stack([ap,(prod-mu_i)/sd_i])
            ah=np.column_stack([ah,(ah[:,0]*ah[:,1]-mu_i)/sd_i])
            meta.update(interaction_mean=mu_i,interaction_sd=sd_i)
            terms.append('standardized_base_product')
        else:
            mu=vp.mean(0);sd=vp.std(0,ddof=0);ap=(vp-mu)/sd;ah=(vh-mu)/sd
        assert np.isfinite(ap).all() and np.isfinite(ah).all() and np.all(sd>0)
        params.append({**model,'terms':terms,'mean':mu.tolist(),'sd_ddof0':sd.tolist(),**meta})
        zp.append(np.pad(ap,((0,0),(0,3-ap.shape[1]))));zh.append(np.pad(ah,((0,0),(0,3-ah.shape[1]))))
    return np.array(zp),np.array(zh),params


def scan(scores,t,e,min_n):
    scores=np.atleast_2d(scores);n=len(t)
    assert np.all(e==1), 'This median calculation is for the complete-event cohorts only.'
    k=np.arange(min_n,n-min_n+1)
    rank=np.argsort(np.argsort(-scores,axis=1,kind='stable'),axis=1,kind='stable')
    high=rank[:,None,:]<k[None,:,None]
    u,v=logrank_matrix(high,t,e)
    stat=np.divide(u*u,v,out=np.full(u.shape,-np.inf),where=v>0)
    ss=np.sort(scores,axis=1)[:,::-1]
    valid=ss[:,k-1]-ss[:,k]>1e-10
    mh=np.take_along_axis(np.sort(np.where(high,t,np.inf),axis=2),np.broadcast_to(((k+1)//2-1)[None,:,None],(*high.shape[:2],1)),axis=2)[:,:,0]
    ml=np.take_along_axis(np.sort(np.where(~high,t,np.inf),axis=2),np.broadcast_to((((n-k)+1)//2-1)[None,:,None],(*high.shape[:2],1)),axis=2)[:,:,0]
    strict=valid&(u>0)&(mh<ml)
    eligible_stat=np.where(strict,stat,-np.inf)
    best=np.argmax(eligible_stat,axis=1);rows=np.arange(len(scores));ok=np.any(strict,axis=1)
    return {'stat':stat,'U':u,'cut':(ss[:,k-1]+ss[:,k])/2,'high':high,'k':k,'valid':valid,
            'median_high':mh,'median_low':ml,'best':best,'ok':ok,'best_stat':eligible_stat[rows,best]}


def logrank_matrix(high,t,e):
    lay=core.layout(t,e);g=high[...,lay['order']]
    st,dd=lay['starts'],lay['deaths'];sel=dd>0;nr=(len(t)-st)[sel];d=dd[sel]
    ng=np.cumsum(g[...,::-1],axis=-1)[...,::-1][...,st[sel]]
    dg=np.add.reduceat(g*lay['e'],st,axis=-1)[...,sel]
    frac=ng/nr;u=np.sum(dg-frac*d,axis=-1)
    factor=np.divide(d*(nr-d),nr-1,out=np.zeros(len(nr),float),where=nr>1)
    v=np.sum(frac*(1-frac)*factor,axis=-1)
    return u,v


def medians_for_masks(high,t):
    k=high.sum(axis=1);n=len(t);a=[];b=[]
    for i in range(len(high)):
        a.append(float(np.sort(t[high[i]])[(k[i]-1)//2]) if k[i] else None)
        b.append(float(np.sort(t[~high[i]])[(n-k[i]-1)//2]) if n-k[i] else None)
    return a,b


def independent_objective(beta,z,t,e,lam):
    eta=z@beta;ll=0.
    for tm in np.unique(t[e==1]):
        risk=t>=tm;dead=(t==tm)&(e==1);d=dead.sum();shift=eta[risk].max()
        r=np.exp(eta[risk]-shift).sum();q=np.exp(eta[dead]-shift).sum();ll+=eta[dead].sum()
        for j in range(d):ll-=np.log(r-j/d*q)+shift
    return -ll/e.sum()+lam*np.dot(beta,beta)/2


def screen():
    start=time.monotonic();p,h,fp,fh,models,protocol=load_data()
    zp,zh,pars=design(fp,fh,models);lam=np.array([m['lambda_'] for m in models])
    tp=p.time_days.to_numpy(float);ep=p.event.to_numpy(int);th=h.time_days.to_numpy(float);eh=h.event.to_numpy(int)
    beta,ll,gradient=core.fit_batch(zp,tp,ep,lam)
    sp=np.einsum('mnp,mp->mn',zp,beta);sh=np.einsum('mnp,mp->mn',zh,beta)
    pub=scan(sp,tp,ep,10);hospital=scan(sh,th,eh,5);rows=np.arange(len(models));jp=pub['best'];jh=hospital['best']
    public_cuts=pub['cut'][rows,jp];fixed=sh>=public_cuts[:,None]
    uf,vf=logrank_matrix(fixed,th,eh);sf=np.divide(uf*uf,vf,out=np.zeros_like(uf),where=vf>0)
    mf_h,mf_l=medians_for_masks(fixed,th)
    cp,qp=core.concordance(tp,ep,sp);ch,qh=core.concordance(th,eh,sh)
    table=[]
    for i,model in enumerate(models):
        kp=int(pub['k'][jp[i]]);pubp=float(stats.chi2.sf(pub['best_stat'][i],1)) if pub['ok'][i] else None
        base={'model_index':i,'id':model['id'],'kind':model['kind'],'features':' + '.join(model['features']),
            'feature_count':len(model['features']),'parameter_count':len(pars[i]['terms']),'lambda_':model['lambda_'],
            'public_eligible':bool(pub['ok'][i]),'public_cutoff':float(public_cuts[i]),'public_ordinary_p':pubp,
            'public_high_n':kp,'public_low_n':len(p)-kp,'public_median_high':float(pub['median_high'][i,jp[i]]),
            'public_median_low':float(pub['median_low'][i,jp[i]]),'public_c_index':float(cp[i]/qp),'hospital_c_index':float(ch[i]/qh)}
        for route in ['public_fixed_cutoff','hospital_adapted_cutoff']:
            if route=='public_fixed_cutoff':
                kh=int(fixed[i].sum());mh,ml=mf_h[i],mf_l[i];u=float(uf[i]);stat=float(sf[i]);cut=float(public_cuts[i]);ok=5<=kh<=18 and u>0 and mh<ml
            else:
                kh=int(hospital['k'][jh[i]]);mh=float(hospital['median_high'][i,jh[i]]);ml=float(hospital['median_low'][i,jh[i]]);u=float(hospital['U'][i,jh[i]]);stat=float(hospital['stat'][i,jh[i]]);cut=float(hospital['cut'][i,jh[i]]);ok=bool(hospital['ok'][i])
            hp=float(stats.chi2.sf(stat,1)) if 0<kh<len(h) else None
            passed=bool(pub['ok'][i] and ok and pubp<.05 and hp<.05)
            table.append({**base,'route':route,'hospital_cutoff':cut,'hospital_high_n':kh,'hospital_low_n':len(h)-kh,
                'hospital_median_high':mh,'hospital_median_low':ml,'hospital_U_high':u,'hospital_logrank_chi2':stat,
                'hospital_ordinary_p':hp,'hospital_direction_and_size_eligible':bool(ok),'both_nominal_significant_same_direction':passed,
                'max_public_hospital_p':max(pubp,hp) if pubp is not None and hp is not None else None})
    table=pd.DataFrame(table);table.to_csv(OUT/'all_models_both_routes.csv',index=False)
    hits=table.loc[table.both_nominal_significant_same_direction].sort_values(['parameter_count','feature_count','max_public_hospital_p','hospital_c_index'],ascending=[True,True,True,False])
    hits.to_csv(OUT/'all_nominal_same_direction_candidates.csv',index=False)
    for i,par in enumerate(pars):
        par['beta']=beta[i,:len(par['terms'])].tolist();par['public_cutoff']=float(public_cuts[i]);par['public_cutoff_eligible']=bool(pub['ok'][i]);par['fit_cohort']='Public46 A/full/ensemble5';par['hospital_weight_refit']=False
    write(OUT/'all_public_fitted_formulas.json',pars)
    np.savez_compressed(OUT/'fit_arrays.npz',public_scores=sp,hospital_scores=sh,beta=beta,public_cuts=public_cuts)
    # The conservative calibration family includes all14 eligible hospital splits
    # for every candidate score. Every eligible fixed-public split is also covered.
    family=hospital['high'][hospital['valid']]
    powers=np.left_shift(np.uint32(1),np.arange(len(h),dtype=np.uint32))
    codes=family.astype(np.uint32)@powers
    codes=np.minimum(codes,((1<<len(h))-1)^codes);codes=np.unique(codes)
    masks=(codes[:,None]&powers[None,:])!=0
    np.savez_compressed(OUT/'permutation_family.npz',masks=masks)
    # Verify refitting and transfer without using hospital outcomes.
    picks=[0,300,599,600,1000,1680,len(models)-1]
    for i in picks:
        b=optimize.minimize(independent_objective,np.zeros(3),args=(zp[i],tp,ep,lam[i]),method='BFGS',options={'gtol':1e-8})
        assert np.allclose(b.x,beta[i],atol=3e-5)
    fh_changed=fh*1.7+11;zp_check,_,pars_changed=design(fp,fh_changed,models)
    assert np.array_equal(zp,zp_check)
    for a,b in zip(pars,pars_changed):
        for key in ['mean','sd_ddof0','knots','interaction_mean','interaction_sd']:
            if key in b:assert a[key]==b[key]
    for i in picks:
        j=jh[i];g=hospital['high'][i,j]
        assert np.isclose(stats.logrank(th[g],th[~g]).pvalue,stats.chi2.sf(hospital['stat'][i,j],1),rtol=1e-10)
    summary={'models':len(models),'routes':2,'unique_two_sided_hospital_partitions':len(masks),
        'total_nominal_same_direction_rows':len(hits),'hit_counts_by_route':hits.groupby('route').size().to_dict(),
        'hit_counts_by_kind':hits.groupby('kind').size().to_dict(),'public_max_gradient':gradient,'screen_seconds':time.monotonic()-start}
    write(OUT/'screen_summary.json',summary)
    write(OUT/'verification_screen.json',{'status':'PASS','Cox_vs_independent_BFGS':True,'public_transform_independent_of_hospital_features':True,'logrank_vs_Scipy':True,'public_only_score_fit':True})
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    print(hits.head(24).to_string(index=False),flush=True)


def calibrate():
    p,h,fp,fh,models,protocol=load_data()
    masks=np.load(OUT/'permutation_family.npz')['masks'];n=len(h);B=protocol['permutation_B']
    t=h.time_days.to_numpy(float);e=h.event.to_numpy(int)
    assert np.all(e==1) and len(np.unique(t))==n
    # Verify all-event, no-tie shortcut against the generic risk-set implementation.
    counts=masks.sum(1);ordered=masks[:,np.argsort(t)]
    risk=np.cumsum(ordered[:,::-1],axis=1)[:,::-1]/np.arange(n,0,-1)
    u=counts-risk.sum(axis=1);v=(risk*(1-risk)).sum(axis=1)
    ug,vg=logrank_matrix(masks,t,e)
    assert np.allclose(u,ug,atol=1e-12) and np.allclose(v,vg,atol=1e-12)
    rng=np.random.default_rng(protocol['permutation_seed']);null=[];start=time.monotonic()
    batch=max(1,min(50,10000000//(len(masks)*n)))
    for first in range(0,B,batch):
        b=min(batch,B-first);order=rng.permuted(np.broadcast_to(np.arange(n),(b,n)),axis=1)
        perm=masks[:,order]
        risk=np.cumsum(perm[:,:,::-1],axis=2)[:,:,::-1]/np.arange(n,0,-1)
        uu=counts[:,None]-risk.sum(axis=2);vv=(risk*(1-risk)).sum(axis=2)
        stat=np.divide(uu*uu,vv,out=np.zeros_like(uu),where=vv>0)
        null.extend(stat.max(axis=0).tolist())
        if (first//500)!=((first+b)//500) or first+b==B:
            print('HOSPITAL_MODEL_PLUS_CUT_PERMUTATIONS',first+b,'/',B,'seconds',round(time.monotonic()-start,1),flush=True)
    null=np.array(null);np.savez_compressed(OUT/'search_permutation_null.npz',maximum_logrank_chi2=null)
    table=pd.read_csv(OUT/'all_models_both_routes.csv')
    table['hospital_model_and_cut_search_adjusted_p']=[float((1+(null>=x-1e-12).sum())/(B+1)) if np.isfinite(x) else None for x in table.hospital_logrank_chi2]
    table.to_csv(OUT/'all_models_with_search_adjustment.csv',index=False)
    hits=table.loc[table.both_nominal_significant_same_direction].sort_values(['parameter_count','feature_count','max_public_hospital_p','hospital_c_index'],ascending=[True,True,True,False])
    hits.to_csv(OUT/'same_direction_candidates_with_adjustment.csv',index=False)
    write(OUT/'calibration_summary.json',{'B':B,'seed':protocol['permutation_seed'],'unique_two_sided_partitions':len(masks),
        'seconds':time.monotonic()-start,'nominal_same_direction_rows':len(hits),
        'search_adjusted_significant_rows':int(hits.hospital_model_and_cut_search_adjusted_p.lt(.05).sum()),
        'correction_scope':'Conditional on public-fitted candidate family; all hospital models+cuts in a conservative two-sided family; not all historical exploration'})
    print(hits.head(24).to_string(index=False),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--institutional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    OUT = args.output
    OUT.mkdir(parents=True, exist_ok=False)
    screen()
    calibrate()
