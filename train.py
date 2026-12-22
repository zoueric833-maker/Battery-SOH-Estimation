"""Nested leave-one-cell-out (LOCO) training."""
from pathlib import Path
import json, hashlib, platform
from itertools import product

ROOT = Path(__file__).resolve().parent

import numpy as np
import pandas as pd
import joblib
import sklearn
import xgboost
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'results'
MODELS = ROOT / 'models'
SPEC = json.loads((DATA/'schema.json').read_text(encoding='utf8'))
XSETS = {'CC':['cc_s'], 'Window':['window_s'], 'All7':list(SPEC['features'])}
Y = SPEC['target']
SEED = 2026
NAMES = ['Linear', 'SVR', 'RF', 'XGBoost', 'GPR']


def load():
    d = pd.read_csv(DATA/'features.csv').sort_values(['cell','cycle']).reset_index(drop=True)
    assert len(d)==621 and d.cell.nunique()==4 and not d.duplicated(['cell','cycle']).any()
    assert set(d.columns)=={'cell','cycle',Y,*XSETS['All7']}
    assert np.isfinite(d[[*XSETS['All7'],Y]]).all().all()
    assert len(SPEC['folds'])==4 and {f['test_cell'] for f in SPEC['folds']}==set(d.cell)
    for f in SPEC['folds']:
        assert set(f['train_cells'])==set(d.cell)-{f['test_cell']}
    return d


def candidates(name):
    if name=='Linear':
        return [{}]
    if name=='SVR':
        return [dict(C=c,gamma=g) for c,g in product([10.,100.],['scale',0.03,0.003])]
    if name=='RF':
        return [dict(min_samples_leaf=m,max_features=f) for m,f in product([1,5],[1.,0.7])]
    if name=='XGBoost':
        return [dict(max_depth=k,n_estimators=n) for k,n in product([2,4],[80,200])]
    if name=='GPR':
        return [dict(length_scale=k,noise_level=n) for k,n in product([1.,4.,12.],[.0025,.025])]
    raise KeyError(name)


def estimator(name, par):
    if name=='Linear':
        reg=LinearRegression()
    elif name=='SVR':
        reg=SVR(kernel='rbf',epsilon=0.5,**par)
    elif name=='GPR':
        kernel=RBF(par['length_scale'],length_scale_bounds='fixed')+WhiteKernel(par['noise_level'],noise_level_bounds='fixed')
        reg=GaussianProcessRegressor(kernel=kernel,optimizer=None,normalize_y=True,alpha=1e-8)
    elif name=='RF':
        return RandomForestRegressor(n_estimators=120,random_state=SEED,n_jobs=1,**par)
    elif name=='XGBoost':
        return xgboost.XGBRegressor(learning_rate=.05,objective='reg:squarederror',tree_method='hist',
                                    n_jobs=1,random_state=SEED,**par)
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(),reg)


def metrics(y,p):
    err=np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
    return dict(mae_pp=np.abs(err).mean(),rmse_pp=np.sqrt(np.mean(err**2)),r2=r2_score(y,p),
                bias_pp=err.mean(),p95_abs_pp=np.percentile(np.abs(err),95))


def save(df, name):
    df.to_csv(OUT/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.12g')


def tune(train,cols,name):
    # Every candidate is scored with out-of-cell predictions on the development cells only.
    partitions=[]
    for cell in sorted(train.cell.unique()):
        a,b=train[train.cell!=cell],train[train.cell==cell]
        assert set(a.cell).isdisjoint(b.cell)
        partitions.append((cell,a[cols],a[Y],b[cols],b[Y]))
    trials=[]
    for par in candidates(name):
        errors={}
        for cell,X,y,V,t in partitions:
            pred=estimator(name,par).fit(X,y).predict(V)
            errors[cell]=float(np.mean(np.abs(np.asarray(pred,float)-t.to_numpy())))
        trials.append(dict(params=json.dumps(par,sort_keys=True),inner_mae_pp=np.mean(list(errors.values())),
                           inner_cell_mae=json.dumps(errors,sort_keys=True)))
    return min(trials,key=lambda row:row['inner_mae_pp']),trials


def fit_experiment():
    d=load()
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    preds,measures,search,choices=[],[],[],[]
    for fold in SPEC['folds']:
        test=fold['test_cell']
        tr=d[d.cell.isin(fold['train_cells'])]
        te=d[d.cell==test]
        assert set(tr.cell).isdisjoint(te.cell) and len(te)+len(tr)==len(d)
        plans=[]
        for key,cols in XSETS.items():
            for name in NAMES:
                best,tries=tune(tr,cols,name)
                meta=dict(test_cell=test,features=key,model=name,train_cells='|'.join(fold['train_cells']))
                search.extend([{**meta,**row} for row in tries])
                plans.append({**meta,**best})
        # Select the entire pipeline in the inner loop, before using any outer labels.
        pick=min(plans,key=lambda m:m['inner_mae_pp'])
        choices.append(pick)
        print('Test',test,'inner choice',pick['features'],pick['model'],flush=True)
        for plan in plans:
            key,name=plan['features'],plan['model']
            cols=XSETS[key]
            reg=estimator(name,json.loads(plan['params'])).fit(tr[cols],tr[Y])
            joblib.dump(reg,MODELS/f"{test}_{key}_{name}.joblib",compress=3)
            p=reg.predict(te[cols]).astype(float)
            selected=plan is pick
            pred=te[['cell','cycle',Y]].copy()
            pred['features'],pred['model'],pred['pred_pct']=key,name,p
            pred['error_pp']=p-te[Y]
            pred['inner_selected']=selected
            extra={}
            if name=='GPR':
                _,std=reg[-1].predict(reg[0].transform(te[cols]),return_std=True)
                pred['gpr_std_pp']=std
                pred['lower95']=p-1.96*std
                pred['upper95']=p+1.96*std
                extra=dict(coverage95=np.mean(np.abs(pred.error_pp)<=1.96*std),mean_width_pp=float(3.92*std.mean()))
            preds.append(pred)
            measures.append({**plan,'n_train':len(tr),'n_test':len(te),'inner_selected':selected,
                             **metrics(te[Y],p),**extra})
    fold_scores=pd.DataFrame(measures)
    oof=pd.concat(preds,ignore_index=True)
    assert len(oof)==len(d)*15 and not oof.duplicated(['features','model','cell','cycle']).any()
    assert np.isfinite(oof.pred_pct).all() and oof.inner_selected.sum()==len(d)
    save(pd.DataFrame(search),'inner_search')
    save(fold_scores,'fold_scores')
    save(oof,'predictions')
    save(oof[oof.inner_selected],'nested_predictions')
    save(fold_scores[fold_scores.inner_selected],'nested_scores')
    summaries=[]
    for key,name in product(XSETS,NAMES):
        g=fold_scores[(fold_scores.features==key)&(fold_scores.model==name)]
        summaries.append(dict(features=key,model=name,mae_pp=g.mae_pp.mean(),rmse_pp=g.rmse_pp.mean(),
            r2=g.r2.mean(),worst_cell=g.loc[g.mae_pp.idxmax(),'test_cell'],worst_mae_pp=g.mae_pp.max(),
            best_mae_pp=g.mae_pp.min(),mean_inner_mae_pp=g.inner_mae_pp.mean()))
    summary=pd.DataFrame(summaries).sort_values('mae_pp')
    save(summary,'macro_scores')
    # Refit each candidate on all four cells only AFTER saving independent predictions.
    # Four-cell validation MAE here is selection information, never a new test result.
    final_trials=[]
    for key,cols in XSETS.items():
        for name in NAMES:
            best,tries=tune(d,cols,name)
            final_trials.extend([dict(features=key,model=name,**trial) for trial in tries])
    save(pd.DataFrame(final_trials),'refit_search')
    choice=min(final_trials,key=lambda v:v['inner_mae_pp'])
    cols=XSETS[choice['features']]
    final=estimator(choice['model'],json.loads(choice['params'])).fit(d[cols],d[Y])
    joblib.dump(final,MODELS/'refit.joblib',compress=3)
    spec=dict(seed=SEED,features=XSETS,target=Y,n=len(d),selection="minimum cell-macro validation MAE",
              refit=choice,refit_columns=cols,versions=dict(python=platform.python_version(),numpy=np.__version__,
              pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,joblib=joblib.__version__),
              data_sha256=hashlib.sha256((DATA/'features.csv').read_bytes()).hexdigest())
    (OUT/'run.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
    print(summary.round(4).to_string(index=False))
    print('Refit',choice)
    return summary


if __name__=='__main__':
    with threadpool_limits(limits=1):
        fit_experiment()

