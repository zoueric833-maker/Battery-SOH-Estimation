"""Post-training sensitivity to simulated test-time voltage measurement noise."""
from train import DATA, OUT, MODELS, SEED, NAMES, XSETS, Y, load, save, metrics, pd, np, joblib, threadpool_limits
from prepare import read_cell, extract


def simulate():
    d=load()
    source=pd.read_csv(DATA/'cycle_audit.csv').query("status=='ok'").copy()
    rows,failures=[],[]
    for idx,(cell,b) in enumerate(d.groupby('cell')):
        rec=read_cell(cell)
        audit=source[source.cell==cell].set_index("cycle")
        charges=[rec[int(audit.at[k,'charge_records'])-1]['data'] for k in b.cycle]
        for sigma in (0,2,5,10):
            trials=[]
            for rep in range(10 if sigma else 1):
                rng=np.random.default_rng([SEED,idx,rep])
                for n,z in enumerate(charges):
                    v=z['Voltage_measured']
                    noisy={**z,'Voltage_measured':v+sigma*.001*rng.standard_normal(len(v))}
                    try:
                        values=extract(noisy)
                    except ValueError as err:
                        failures.append(dict(cell=cell,cycle=int(b.cycle.iloc[n]),sigma_mv=sigma,
                                             rep=rep,reason=str(err)))
                        values={}
                    trials.append(dict(rep=rep,cycle=int(b.cycle.iloc[n]),soh_pct=b[Y].iloc[n],**values))
            samples=pd.DataFrame(trials)
            if sigma==0:
                np.testing.assert_allclose(samples[XSETS['All7']],b[XSETS['All7']],rtol=1e-8,atol=1e-8)
            samples=samples.dropna()
            for name in NAMES:
                est=joblib.load(MODELS/f"{cell}_All7_{name}.joblib")
                samples['pred']=est.predict(samples[XSETS['All7']])
                for rep,u in samples.groupby('rep'):
                    rows.append(dict(cell=cell,sigma_mv=sigma,rep=rep,model=name,n=len(u),total=len(b),
                                     **metrics(u[Y],u.pred)))
    df=pd.DataFrame(rows)
    save(pd.DataFrame(failures,columns=['cell','cycle','sigma_mv','rep','reason']),'noise_failures')
    save(df,'noise_by_cell')
    assert len(df)==4*31*5
    avg=df.groupby(['model','sigma_mv','rep']).mae_pp.mean().reset_index()
    macro=avg.groupby(['model','sigma_mv']).mae_pp.agg(['mean','std','min','max']).reset_index()
    save(macro,'noise_macro')
    print(macro.pivot(index='model',columns='sigma_mv',values='mean').round(4))
    print('Excluded noisy cases per model:',(df.total-df.n).groupby(df.model).sum().to_dict())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        simulate()
