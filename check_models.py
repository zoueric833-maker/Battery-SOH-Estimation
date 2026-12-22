"""Verify saved fold estimators, input lineage, validation decisions, scores and cross-cell coverage."""
from train import *
from prepare import read_cell, extract


def verify():
    d=load()
    scores=pd.read_csv(OUT/'fold_scores.csv')
    inner=pd.read_csv(OUT/'inner_search.csv')
    predictions=pd.read_csv(OUT/'predictions.csv')
    macro=pd.read_csv(OUT/'macro_scores.csv')
    audit=pd.read_csv(DATA/'cycle_audit.csv').query("status=='ok'")
    assert len(scores)==60 and len(macro)==15 and len(predictions)==9315
    cfg=json.loads((OUT/'run.json').read_text())
    assert hashlib.sha256((DATA/'features.csv').read_bytes()).hexdigest()==cfg['data_sha256']
    for f in SPEC["folds"]:
        cell=f['test_cell']
        test=d[d.cell==cell]
        train=d[d.cell!=cell]
        rec=read_cell(cell)
        for row in audit[audit.cell==cell].itertuples():
            i,j=int(row.charge_records),row.discharge_record
            assert i<j and rec[i-1]['type']=='charge' and rec[j-1]['type']=='discharge'
            v=test[test.cycle==row.cycle].iloc[0]
            assert np.isclose(v[Y],rec[j-1]['data']['Capacity']*50)
            np.testing.assert_allclose(v[XSETS['All7']].to_numpy(float),
                list(extract(rec[i-1]['data']).values()),atol=1e-8,rtol=1e-8)
        s=scores[scores.test_cell==cell]
        assert s.inner_selected.sum()==1 and s.loc[s.inner_mae_pp.idxmin(),'inner_selected']
        for item in s.itertuples():
            tr=set(item.train_cells.split('|'))
            assert tr==set(train.cell) and cell not in tr
            assert len(train)==item.n_train and len(test)==item.n_test
            c=inner[(inner.test_cell==cell)&(inner.model==item.model)&(inner.features==item.features)]
            assert len(c)==len(candidates(item.model))
            for q in c.itertuples():
                val=json.loads(q.inner_cell_mae)
                assert set(val)==tr and np.isclose(np.mean(list(val.values())),q.inner_mae_pp)
            assert np.isclose(c.inner_mae_pp.min(),item.inner_mae_pp)
            assert item.params==c.loc[c.inner_mae_pp.idxmin(),'params']
            cols=XSETS[item.features]
            est=joblib.load(MODELS/f"{cell}_{item.features}_{item.model}.joblib")
            assert est.n_features_in_==len(cols)
            if hasattr(est, 'feature_names_in_'):
                assert list(est.feature_names_in_)==cols
            else:
                # Some XGBoost wheels accept DataFrames as unnamed NumPy arrays.
                assert item.model=='XGBoost'
                rebuilt=estimator(item.model,json.loads(item.params)).fit(train[cols],train[Y])
                np.testing.assert_allclose(rebuilt.predict(test[cols]),est.predict(test[cols]))
            if hasattr(est,'steps'):
                np.testing.assert_allclose(est[0].mean_,train[cols].mean())
            p=predictions[(predictions.cell==cell)&(predictions.model==item.model)&(predictions.features==item.features)]
            np.testing.assert_array_equal(p.cycle,test.cycle)
            np.testing.assert_allclose(p[Y],test[Y])
            np.testing.assert_allclose(p.pred_pct,est.predict(test[cols]),atol=1e-7)
            err=p.pred_pct-p[Y]
            np.testing.assert_allclose(p.error_pp,err,atol=1e-8)
            assert (p.inner_selected==item.inner_selected).all()
            assert np.isclose(np.abs(err).mean(),item.mae_pp)
            assert np.isclose(np.sqrt((err**2).mean()),item.rmse_pp)
            assert np.isclose(1-(err**2).sum()/((p[Y]-p[Y].mean())**2).sum(),item.r2)
            if item.model=='GPR':
                assert np.isclose(p[Y].between(p.lower95,p.upper95).mean(),item.coverage95)
    for k in macro.itertuples():
        g=scores[(scores.features==k.features)&(scores.model==k.model)]
        assert len(g)==4 and g.test_cell.nunique()==4
        np.testing.assert_allclose(g[['mae_pp','rmse_pp','r2']].mean(),[k.mae_pp,k.rmse_pp,k.r2])
    chosen=pd.read_csv(OUT/'nested_predictions.csv')
    pd.testing.assert_frame_equal(predictions[predictions.inner_selected].reset_index(drop=True),chosen)
    assert len(chosen)==621 and not chosen.duplicated(['cell','cycle']).any()
    fitted=joblib.load(MODELS/'refit.joblib')
    assert np.isfinite(fitted.predict(d[cfg['refit_columns']])).all()
    print('Verified: 621 raw pairs, 60 estimators, 9315 predictions, nested choices and 15 macro scores.')
    print('Nested mean:',scores[scores.inner_selected][['mae_pp','rmse_pp','r2']].mean().to_dict())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        verify()
