"""Render the complete matched continuation comparison in both languages."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

SEEDS = [101, 202, 303, 404, 505]
METHODS = ['Fresh-SA-LAC', 'Fresh-post-upload']

def render(here):
    here=Path(here)
    rows=json.loads((here/'results/seed_summary.json').read_text())
    pairs=json.loads((here/'results/paired_effects.json').read_text())
    lookup={(r['method'],r['current_gain'],r['training_seed']):r for r in rows if r['checkpoint']==500}
    if not all((m,g,s) in lookup for m in METHODS for g in [0.,1.,2.] for s in SEEDS):
        return
    def values(m,key,g=0.):return np.array([lookup[m,g,s][key] for s in SEEDS])
    def mean_sd(m,key):
        v=values(m,key)
        return f'${v.mean():.3f}\\pm{v.std(ddof=1):.3f}$'
    def effect(key,g):
        p=next(p for p in pairs if p['comparator']=='Fresh-post-upload' and p['current_gain']==g and p['metric']==key)
        return f"${p['difference_salac_minus_comparator']:.2f}\\;[{p['ci95_low']:.2f},{p['ci95_high']:.2f}]$"
    def table(caption,header,body,label):
        return ('\\begin{table}[htbp]\\centering\\small\n\\caption{'+caption+'}\\label{tab:'+label+'}\n'
                '\\begin{tabular}{@{}'+('l'+'r'*(len(body[0])-1))+'@{}}\\toprule\n'+header+r' \\'+'\n\\midrule\n'
                +''.join(' & '.join(r)+r' \\'+'\n' for r in body)+'\\bottomrule\\end{tabular}\\end{table}\n')
    fig,axes=plt.subplots(1,2,figsize=(7,2.65),layout='constrained')
    for ax,key,label in zip(axes,['completed_uploads','completed_payload_mb'],
                           ['(a) Completed services','(b) Completed payload (Mb)']):
        v=[values(m,key) for m in METHODS]
        for a,b in zip(*v):ax.plot([0,1],[a,b],color='#bcc3ca',lw=.6,alpha=.7,zorder=1)
        maximum=0.
        for i,(vals,color) in enumerate(zip(v,['#2166ac','#b45a40'])):
            ci=2.776445105*vals.std(ddof=1)/np.sqrt(5)
            maximum=max(maximum,float(vals.max()),float(vals.mean()+ci))
            ax.scatter(i+np.linspace(-.045,.045,5),vals,s=22,facecolors='white',edgecolors=color,zorder=3)
            ax.errorbar(i,vals.mean(),yerr=ci,fmt='D',color=color,capsize=4,markersize=4,zorder=4)
        ax.set_xticks([0,1],['SA-LAC\n(retrained)','Post-upload\ncontinuation'])
        ax.set_xlim(-.3,1.3);ax.set_ylim(0,maximum*1.08);ax.set_xlabel(label);ax.grid(axis='y',alpha=.2)
    for ext in ['pdf','svg','png']:
        fig.savefig(here/'figures'/f'fresh_post_upload.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    budgets=json.loads((here.parent/'training/training_budget_summary.json').read_text())
    assert len(budgets)==10 and all(b['all_500_complete'] for b in budgets)
    assert all(b['nominal_steps']==250000 and b['optimizer_updates_auv0']==249001
               and b['optimizer_updates_auv1']==249001 and b['unresolved_macro_records']==0 for b in budgets)
    tails=[b['extra_tail_steps'] for b in budgets if b['variant']=='post_upload_q_segment_l']
    tail_range=f'{min(tails)}--{max(tails)}'
    for cn in [False,True]:
        text=['% Generated from all five seeds and all three current conditions.\n']
        if cn:
            text.append('两组各五个训练种子均完成 500 回合；新增评估覆盖三个海流条件，共 600 个评估回合。'
                        '重新训练的 SA-LAC 与正确上传后续接对照使用同一训练器、架构和辅助学习设置。'
                        '表~\\ref{tab:fresh_nominal} 显示，分段学习在名义环境下平均完成 20.46 次服务、19.959 Mb 载荷，'
                        '续接对照分别为 0.12 次和 0.084 Mb。五个训练种子上的两项差值均为正；'
                        '配对完成数增益为 '+effect('completed_uploads',0.)+'，载荷增益为 '+effect('completed_payload_mb',0.)+' Mb。\n\n'
                        '这一结果支持在已测试的 500 回合预算下采用分段学习。正确处理服务时长和上传后状态后，'
                        '续接对照仍产生很少的完成服务，因此入口处的错误自举并不能单独解释本次对照的差距。'
                        '这是一项固定任务奖励和训练预算下的学习时域比较，并非对所有 SMDP 学习器的普遍排序。\n')
        else:
            text.append('Both controls completed five training seeds at 500 episodes. Evaluation covers three current conditions '
                        'and 600 episodes. The retrained SA-LAC and duration-correct post-upload control share the trainer, '
                        'architecture, and auxiliary-learning settings. In the nominal environment, segment learning completes '
                        '20.46 services and 19.959 Mb on average, compared with 0.12 services and 0.084 Mb for continuation '
                        '(Table~\\ref{tab:fresh_nominal}). Every training seed favors segment learning on both outcomes. '
                        'The paired count gain is '+effect('completed_uploads',0.)+'; the payload gain is '
                        +effect('completed_payload_mb',0.)+' Mb.\n\n'
                        'This supports segment learning at the tested 500-episode budget. The continuation control produces '
                        'few completed services even with correct service duration and post-upload states, so an incorrect entry '
                        'bootstrap alone cannot explain this comparison. The experiment compares learning horizons under the '
                        'specified task reward and training budget, rather than ranking all SMDP learners.\n')
        names=['SA-LAC（重新训练）','上传后续接'] if cn else ['SA-LAC (retrained)','Post-upload continuation']
        body=[[name,mean_sd(m,'completed_uploads'),mean_sd(m,'completed_payload_mb')] for name,m in zip(names,METHODS)]
        text.append(table('名义条件下同训练器对照：五种子均值 $\\pm$ SD；每种子 20 个场景。' if cn else
                          'Same-trainer nominal comparison: five-seed mean $\\pm$ SD; 20 scenarios per seed.',
                          '方法 & 完成服务数 & 完成载荷（Mb）' if cn else 'Method & Completed services & Completed payload (Mb)',body,'fresh_nominal'))
        caption=('重新训练的分段控制组与正确上传后续接控制组。线连接同一训练种子的均值；空心点为种子均值，'
                 '菱形和误差条为均值及边际 95\\% $t$ 区间。配对差值区间见表~\\ref{tab:fresh_paired}。' if cn else
                 'Retrained segment control and duration-correct continuation. Lines connect matching training-seed means; '
                 'open points show seed means, and diamonds/bars show means and marginal 95\\% $t$ intervals. '
                 'Paired difference intervals are reported in Table~\\ref{tab:fresh_paired}.')
        text.append('\\begin{figure}[htbp]\\centering\n\\includegraphics[width=\\textwidth]{experiments/figures/fresh_post_upload.pdf}\n'
                    '\\caption{'+caption+'}\\label{fig:fresh_post_upload}\n\\end{figure}\n')
        body=[[str(int(g)),effect('completed_uploads',g),effect('completed_payload_mb',g)] for g in [0.,1.,2.]]
        text.append(table('分段控制组减去续接控制组：均值 [配对 95\\% CI]。增益为海流环量倍率，0 为名义条件。' if cn else
                          'Segment minus continuation: mean [paired 95\\% CI]. Gain is the circulation multiplier; 0 denotes nominal conditions.',
                          '增益 & 完成服务数 & 完成载荷（Mb）' if cn else 'Gain & Completed services & Completed payload (Mb)',body,'fresh_paired'))
        text.append('\\FloatBarrier\n\\clearpage\n\\subsubsection*{'+('训练预算核验' if cn else 'Verified training budgets')+'}\n')
        if cn:
            text.append('全部十次训练均完成每 AUV 249,001 次优化更新，每次运行有 250,000 个名义环境步。'
                        '续接控制组在 rollout 截断后额外模拟 '+tail_range+' 步，以获取完整的上传后状态；'
                        '这些尾段不加入运动 replay，也不执行优化更新，未解决的宏转移数为零。'
                        '评估始终在 $T=500$ 结束。共同种子对应共同初始化；后续随机数消耗与轨迹有关，'
                        '不意味着完全相同的逐步数据到达序列。\n')
        else:
            text.append('All ten runs completed 249,001 optimizer updates per AUV and 250,000 nominal environment steps. '
                        'Continuation used '+tail_range+' additional simulator steps after rollout cutoffs to obtain complete '
                        'post-upload states. These tails contribute no motion replay or optimizer updates, and no unresolved '
                        'macro-transition remains. Evaluation ends at $T=500$. Common seeds share initialization; '
                        'trajectory-dependent random-number consumption does not imply identical subsequent arrival streams.\n')
        body=[[names[0],'250,000','249,001','0'],[names[1],'250,000','249,001',tail_range]]
        text.append(table('每次运行的实际预算；尾段给出五个种子的范围。' if cn else 'Actual per-run budgets; tail steps show the range over five seeds.',
                          '方法 & 名义步数 & 更新/AUV & 尾段步数' if cn else 'Method & Nominal steps & Updates/AUV & Tail steps',body,'fresh_budget'))
        text.append('\\FloatBarrier\n')
        dst=here.parent/('translations/sections/training_results_cn.tex' if cn else 'sections/training_results.tex')
        dst.write_text(''.join(text))
