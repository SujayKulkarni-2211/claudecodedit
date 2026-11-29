import json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42})
B=json.load(open('data/build_timeline.json'))
m=lambda s:int(s[:2])*60+int(s[3:])
t0=m(B['notebook_created'])
fig,ax=plt.subplots(figsize=(7.16,1.55))
ACC,GREY='#1f5fa8','#8c8c8c'
for i,(k,v) in enumerate(B['code_versions'].items()):
    ax.plot(m(v)-t0,2,'|',ms=12,mew=1.6,color=ACC); ax.text(m(v)-t0,2.3 if i%2==0 else 2.62,k,ha='center',fontsize=5.3)
for k,v in B['plans'].items():
    n=3 if k.endswith('x3') else 1
    ax.plot(m(v)-t0,1,'o',ms=2.5+1.2*n,color=GREY,alpha=0.8)
for name,v,kind in B['videos']:
    col=ACC if ('published' in kind or 'song attached' in kind) else GREY
    ax.plot(m(v)-t0,0,'x' if 'failed' in kind else 's',ms=4,color=col)
for lab,y in {'code versions':2,'plan revisions':1,'videos written':0}.items(): ax.text(-3,y,lab,ha='right',va='center',fontsize=6.5)
ax.annotate('first draft reel',(m('08:03')-t0,0),xytext=(0,-11),textcoords='offset points',ha='center',fontsize=5.8)
ax.annotate('failed render',(m('08:29')-t0,0),xytext=(0,-11),textcoords='offset points',ha='center',fontsize=5.8)
ax.annotate('six published reels',(m('09:28')-t0,0),xytext=(0,-11),textcoords='offset points',ha='center',fontsize=5.8)
ax.set_yticks([]); ax.set_ylim(-0.75,2.9); ax.set_xlim(-2,m('09:36')-t0)
ax.set_xlabel('minutes since the notebook was created (07:11 UTC)')
fig.tight_layout(pad=0.3); fig.subplots_adjust(left=0.1); fig.savefig('figs/fig_build.pdf')
