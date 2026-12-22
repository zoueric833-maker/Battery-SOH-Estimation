"""Figures use only outer-fold predictions or their aggregate scores."""
from charts import plt, FIG, finish, LinearSegmentedColormap, INK, np, pd
from train import OUT, DATA

LABEL={'Linear':'线性回归','SVR':'SVR','GPR':'高斯过程','RF':'随机森林','XGBoost':'XGBoost'}
ORDER=['Linear','GPR','SVR','RF','XGBoost']
TEAL='#006e72'
RUST='#c04d22'


def draw_models():
    FIG.mkdir(exist_ok=True)
    scores=pd.read_csv(OUT/'fold_scores.csv')
    means=pd.read_csv(OUT/'macro_scores.csv')
    pred=pd.read_csv(OUT/'predictions.csv').query("features == 'All7'")
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.1),layout='constrained',gridspec_kw={'width_ratios':[3,4]})
    blocks=[means.pivot(index='model',columns='features',values='mae_pp').loc[ORDER,['Window','CC','All7']],
            scores.query("features=='All7'").pivot(index='model',columns='test_cell',values='mae_pp').loc[ORDER]]
    blocks[0].columns=['局部用时','恒流时长','七特征']
    for ax,mat,name in zip(axes,blocks,['三组输入 · 四节电池等权平均','七特征 · 分电池测试']):
        ax.set_title(name,loc="left",fontsize=13)
        ax.imshow(mat,vmin=0,vmax=5,aspect='auto',cmap=LinearSegmentedColormap.from_list('err',['#006569','#e0f1ee','#fff3df','#be4d21']))
        ax.set_xticks(range(len(mat.columns)),mat.columns)
        ax.xaxis.tick_top()
        ax.set_yticks(range(5),[LABEL[x] for x in mat.index])
        ax.tick_params(pad=8)
        for (i,j),v in np.ndenumerate(mat.to_numpy()):
            ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v<.8 or v>4.15 else INK,
                    weight='bold' if v==mat.iloc[:,j].min() else 'normal')
    finish(fig,'05_model_comparison')

    fig,axes=plt.subplots(2,2,sharex=True,sharey=True,figsize=(11.6,6.6),layout='constrained')
    for ax,(cell,g) in zip(axes.flat,pred.query("model=='Linear'").groupby('cell')):
        ax.plot(g.cycle,g.soh_pct,lw=2.2,c=INK,label='实测 SOH')
        ax.plot(g.cycle,g.pred_pct,lw=1.8,c=RUST,ls='--',label='线性回归估计')
        ax.set_title(f'{cell}    MAE = {g.error_pp.abs().mean():.3f} 个百分点',loc='left',fontsize=12)
        ax.set(xticks=[2,40,80,120,160],ylim=(54,105),xlim=(0,172))
        if ax.get_subplotspec().is_first_col(): ax.set_ylabel('SOH (%)')
        if ax.get_subplotspec().is_last_row(): ax.set_xlabel('放电序号')
    axes[0,0].legend(loc='lower left',fontsize=9)
    finish(fig,'06_loco_curves')

    d=pd.read_csv(DATA/'features.csv')
    g=pred.query("cell=='B0018' and model=='GPR'")
    other=pred.query("cell=='B0018' and model=='Linear'")
    fig,(left,right)=plt.subplots(1,2,figsize=(11.6,4.4),layout='constrained',gridspec_kw={'width_ratios':[4,6]})
    for y,(cell,sub) in enumerate(d.groupby('cell')):
        col=RUST if cell=='B0018' else TEAL
        q=sub.peak_temp_c.quantile([0,.25,.5,.75,1]).to_numpy()
        left.plot(q[[0,4]],[y,y],lw=1.8,color=col)
        left.plot(q[[1,3]],[y,y],lw=10,color=col,solid_capstyle='butt')
        left.plot(q[2],y,'o',c='white',mec=col,ms=6)
    left.axvline(d.loc[d.cell!='B0018','peak_temp_c'].max(),ls='--',color='#798c9c',lw=1.2)
    left.set(yticks=range(4),yticklabels=sorted(d.cell.unique()),ylim=(3.6,-.6),xlabel='充电最高温度 (°C)')
    left.set_title('温度分布与训练范围',loc='left',fontsize=12)
    right.fill_between(g.cycle,g.lower95,g.upper95,color='#bededb',alpha=.78,label='GPR 名义 95% 区间')
    right.plot(g.cycle,g.soh_pct,color=INK,lw=1.8,label='实测')
    right.plot(g.cycle,g.pred_pct,color=TEAL,lw=1.8,label='GPR')
    right.plot(other.cycle,other.pred_pct,color=RUST,lw=1.4,ls='--',label='线性回归')
    right.set(xlabel='放电序号',ylabel='SOH (%)',ylim=(62,96))
    right.legend(loc='lower left',fontsize=9,ncol=2,columnspacing=.8)
    right.set_title('B0018 留出测试',loc='left',fontsize=12)
    finish(fig,'07_b0018')


if __name__=='__main__':
    draw_models()
