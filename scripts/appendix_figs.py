import sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, numpy as np
R,O=sys.argv[1],sys.argv[2]
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
d=pd.read_csv(f'{R}/data/clean.csv',parse_dates=['date'])
order=['WE2','WE4','WE6','WE8','WE9','WE12','WE13','WE14','WE15','WE16']; cols=plt.cm.tab10(np.arange(10))
fig,ax=plt.subplots(1,3,figsize=(12,3.6),dpi=300,gridspec_kw=dict(width_ratios=[1,1.25,1]))
ct=pd.crosstab(d.year,d.site)[order]; bottom=np.zeros(len(ct))
for i,s in enumerate(order):
    ax[0].bar(ct.index,ct[s],bottom=bottom,color=cols[i],label=s,width=.8); bottom+=ct[s].values
ax[0].set_xticks(ct.index); ax[0].set_xticklabels(ct.index,rotation=90); ax[0].set_ylabel('Samples'); ax[0].set_title('(a) Samples per year and station',loc='left')
ax[0].set_ylim(0,330); ax[0].legend(ncol=5,fontsize=5.5,frameon=False,loc='upper left',columnspacing=.8,handlelength=1)
names={'temp':'Water temperature','ctd_cond':'Specific conductivity','turbidity':'Turbidity','ctd_do':'Dissolved oxygen','ctd_par':'PAR','ctd_beam':'Beam attenuation','ctd_trans':'Beam transmission','secchi':'Secchi depth','station_depth':'Station depth','sample_depth_m':'Sample depth','wind':'Wind speed','wave':'Wave height','chl':'Chl-a (target)','pmc':'pMC (target)'}
mf=d.groupby('year')[list(names)].apply(lambda g:g.isna().mean()).T
im=ax[1].imshow(mf.values,aspect='auto',cmap='Greys',vmin=0,vmax=1)
ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels([names[k] for k in mf.index]); ax[1].set_xticks(range(mf.shape[1])); ax[1].set_xticklabels(mf.columns,rotation=90)
ax[1].set_title('(b) Fraction missing, in-situ inputs and targets',loc='left'); cb=plt.colorbar(im,ax=ax[1],fraction=.04); cb.set_label('Fraction missing')
for s in ax[1].spines.values(): s.set_visible(False)
obs=d.pmc.notna()&(d.pmc_cens==0); cen=d.pmc.notna()&(d.pmc_cens==1)
ax[2].scatter(d.doy,np.expm1(d.chl),s=3,alpha=.35,color='#2f6b9a',label='Chl-a')
ax[2].scatter(d.doy[obs],np.expm1(d.pmc[obs]),s=3,alpha=.5,color='#c4572a',label='pMC, measured')
ax[2].scatter(d.doy[cen],np.expm1(d.pmc[cen]),s=6,marker='v',facecolors='none',edgecolors='#c4572a',lw=.4,alpha=.6,label='pMC, below detection')
ax[2].axhline(1,color='k',lw=.6,ls='--'); ax[2].text(85,1.15,'1 µg/L',fontsize=6)
ax[2].set_yscale('log'); ax[2].set_xlabel('Day of year'); ax[2].set_ylabel('Concentration (µg/L)'); ax[2].set_title('(c) Seasonality of the targets',loc='left'); ax[2].legend(fontsize=6,frameon=False,markerscale=2)
plt.tight_layout(); plt.savefig(f'{O}/figA1_data.png',dpi=300)

imp=pd.read_csv(f'{R}/tables/table6_perm_importance.csv',header=[0,1],index_col=0)
imp.columns=['XGBoost, random split','TIDE-Net, random split','XGBoost, last-year hold-out','TIDE-Net, last-year hold-out']
lab={**names,'is_bottom':'Bottom sample','doy_sin':'Day of year (sin)','doy_cos':'Day of year (cos)'}
imp=imp.loc[imp.iloc[:,1].sort_values().index]
fig,ax=plt.subplots(figsize=(6.5,5.2),dpi=300); y=np.arange(len(imp)); h=.2; cc=['#9ecae1','#3182bd','#fdae6b','#e6550d']
for k,c in enumerate(imp.columns): ax.barh(y+(1.5-k)*h,imp[c],h,color=cc[k],label=c)
ax.set_yticks(y); ax.set_yticklabels([lab.get(i,i) for i in imp.index]); ax.axvline(0,color='k',lw=.5)
ax.set_xlabel('Permutation importance (decrease in Chl-a R²)'); ax.legend(frameon=False,fontsize=7,loc='lower right')
plt.tight_layout(); plt.savefig(f'{O}/figA2_importance.png',dpi=300)

t=pd.read_csv(f'{R}/tables/table2_main.csv')
models=['Climatology','Persistence','Ridge','RF','XGBoost','MLP-E','TIDE-Net-E']; mc=['#bbbbbb','#888888','#8c6d31','#31a354','#756bb1','#e6550d','#1f4e79']
fig,axs=plt.subplots(2,2,figsize=(9,5.8),dpi=300,sharex=True); P=['P0','P1','P2','P3','P4','P5']
for i,task in enumerate(['NOW-LC','FC-1']):
    for j,tg in enumerate(['chl','pmc']):
        a=axs[i,j]
        for k,m in enumerate(models):
            s=t[(t.task==task)&(t.target==tg)&(t.model==m)].set_index('protocol').reindex(P).CRPS_mean
            if s.isna().all(): continue
            a.plot(np.arange(6)+(k-3)*0.06,s.values,'s' if m=='TIDE-Net-E' else 'o',ms=5 if m=='TIDE-Net-E' else 4,color=mc[k],label=m,ls='none')
        a.set_title(f"({'abcd'[2*i+j]}) {task}, {'Chl-a' if tg=='chl' else 'pMC'}",loc='left'); a.set_xticks(range(6)); a.set_xticklabels(P)
        if j==0: a.set_ylabel('CRPS (log1p scale)')
h,l=[],[]
for a in axs.flat:
    for hh,ll in zip(*a.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
fig.legend(h,l,loc='lower center',ncol=7,frameon=False,fontsize=7); plt.tight_layout(rect=(0,0.05,1,1))
plt.savefig(f'{O}/figA3_crps.png',dpi=300)
