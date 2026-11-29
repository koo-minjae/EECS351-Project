"""Reproducible development selection and held-out evaluation. See README.md.
python final_analysis.py develop
python final_analysis.py evaluate
No network, machine learning, voice identification or speaker separation.
"""
from pathlib import Path
import argparse, csv, hashlib, json, platform, time
import numpy as np
import scipy
from scipy import signal
from scipy.io import wavfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT=ROOT/'outputs'; FIG=OUT/'figures'; AUDIO=OUT/'audio'
P=json.loads((ROOT/'protocol.json').read_text()); FS=P['sample_rate']
SPEAKERS=[('5703-47212-0000','Garth Comira'),('198-209-0000','Heather Barnett')]
CONDS=['rumble_hum','white_noise']; METHODS=P['candidates']
LABEL={'rumble_hum':'Rumble + hum','white_noise':'White noise'}
MLABEL={'unfiltered':'Unfiltered','baseline':'150–4000 Hz FIR','candidate':'Selected band FIR',
        'notch':'60 Hz notch','combined':'Notch + band FIR'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'figure.facecolor':'white','axes.titlepad':9})

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save_json(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False))
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def load_segment(fid,start,stop):
    fs,raw=wavfile.read(ROOT/'data'/f'{fid}.wav')
    assert fs==FS and raw.dtype==np.int16 and raw.ndim==1
    s=raw[int(start*fs):int(stop*fs)].astype(float)/32768
    assert len(s)==round((stop-start)*fs)
    return s-s.mean()
def noises(n,seed):
    rng=np.random.default_rng(seed)
    white=rng.normal(size=n)
    rumble=signal.sosfilt(signal.butter(4,300,fs=FS,output='sos'),rng.normal(size=n))
    rumble=rumble/np.std(rumble)+.5*np.sin(2*np.pi*60*np.arange(n)/FS)
    return {'rumble_hum':rumble,'white_noise':white}
def mix(s,v0,db):
    v=v0*np.sqrt(np.sum(s*s)/(np.sum(v0*v0)*10**(db/10)))
    return s+v,v
def snr(s,y):
    e=np.sum((y-s)**2)
    return float(10*np.log10(np.sum(s*s)/max(e,np.finfo(float).tiny)))
def design_fir(band,fs=FS,taps=513):
    return signal.firwin(taps,band,pass_zero=False,window='hamming',fs=fs)
def fir_apply(x,h):
    d=(len(h)-1)//2
    return signal.convolve(x,h,mode='full')[d:d+len(x)]
def notch_apply(x):
    b,a=signal.iirnotch(P['notch_hz'],P['notch_Q'],fs=FS)
    # Offline zero-phase operation. Its effective response is |H|^2.
    pad=2*FS
    z=np.pad(x,(pad,pad),mode='constant')
    return signal.filtfilt(b,a,z,padtype=None,padlen=0)[pad:pad+len(x)]
def process(x,condition,method):
    if method=='unfiltered': return x.copy()
    if method=='notch': return notch_apply(x)
    band=P['baseline_band'] if method=='baseline' else P['candidate_bands'][condition]
    z=notch_apply(x) if method=='combined' else x
    return fir_apply(z,design_fir(band))
def measurements(s,x,v,y,condition,method):
    sf=process(s,condition,method); vf=process(v,condition,method)
    assert np.all(np.isfinite(y)) and y.shape==s.shape
    assert np.allclose(y,sf+vf,rtol=1e-9,atol=1e-10), 'Linearity/alignment failed'
    return dict(input_snr_db=snr(s,x),output_snr_db=snr(s,y),delta_snr_db=snr(s,y)-snr(s,x),
       clean_only_snr_db=snr(s,sf) if method!='unfiltered' else '',
       noise_attenuation_db=float(10*np.log10(np.sum(v*v)/np.sum(vf*vf))),
       filtered_component_snr_db=float(10*np.log10(np.sum(sf*sf)/np.sum(vf*vf))))
def run_split(interval,seeds,split):
    rows=[]; cases={}
    for i,(fid,speaker) in enumerate(SPEAKERS):
        s=load_segment(fid,*interval)
        for cond,v0 in noises(len(s),seeds[i]).items():
            for db in P['snrs_db']:
                x,v=mix(s,v0,db); assert abs(snr(s,x)-db)<1e-10
                cid=f'{fid}_{cond}_{db}dB'; ys={}
                for m in METHODS:
                    y=process(x,cond,m); ys[m]=y
                    rows.append(dict(case_id=cid,split=split,speaker=speaker,file_id=fid,
                      start_s=interval[0],stop_s=interval[1],seed=seeds[i],condition=cond,
                      nominal_snr_db=db,method=m,**measurements(s,x,v,y,cond,m)))
                cases[cid]=dict(clean=s,noise=v,noisy=x,outputs=ys,condition=cond,speaker=speaker,db=db)
    assert len(rows)==12*len(METHODS)
    return rows,cases
def summarize(rows):
    summary=[]
    for cond in CONDS:
        for m in METHODS:
            rr=[r for r in rows if r['condition']==cond and r['method']==m]
            a=np.array([r['delta_snr_db'] for r in rr])
            summary.append(dict(condition=cond,method=m,n=len(a),mean_delta_db=float(a.mean()),
             min_delta_db=float(a.min()),max_delta_db=float(a.max()),improved=int(np.sum(a>1e-9)),
             mean_output_db=float(np.mean([r['output_snr_db'] for r in rr]))))
    return summary
def figsave(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)
def develop():
    rows,_=run_split(P['development_interval'],P['development_seeds'],'development')
    summary=summarize(rows)
    selected={c:max([r for r in summary if r['condition']==c],key=lambda r:r['mean_delta_db'])['method'] for c in CONDS}
    write_csv(OUT/'development_results.csv',rows);write_csv(OUT/'development_summary.csv',summary)
    frozen=dict(protocol_sha256=sha(ROOT/'protocol.json'),analysis_sha256=sha(__file__),
      data_sha256={fid:sha(ROOT/'data'/f'{fid}.wav') for fid,_ in SPEAKERS},
      selected=selected,criterion=P['selection'],development_summary=summary,
      final_intervals_evaluated=False)
    save_json(ROOT/'frozen_selection.json',frozen)
    print(json.dumps({'selected':selected,'development_summary':summary},indent=2))
def sampling_experiment():
    rows=[]
    for i,(fid,speaker) in enumerate(SPEAKERS):
        s=load_segment(fid,*P['demonstration_interval'])
        for cond,v0 in noises(len(s),P['sampling_seeds'][i]).items():
            for db in P['snrs_db']:
                x,v=mix(s,v0,db)
                for fs,taps in [(16000,513),(8000,257)]:
                    sr=s if fs==FS else signal.resample_poly(s,1,2)
                    xr=x if fs==FS else signal.resample_poly(x,1,2)
                    h=design_fir([80,3400],fs,taps); y=fir_apply(xr,h)
                    # Timing only filtering, not resampling; median of 21 warm runs.
                    times=[]
                    for _ in range(21):
                        t=time.perf_counter();fir_apply(xr,h);times.append(time.perf_counter()-t)
                    common=y if fs==FS else signal.resample_poly(y,2,1)[:len(s)]
                    rows.append(dict(speaker=speaker,condition=cond,nominal_16k_snr_db=db,fs=fs,taps=taps,
                     input_rate_specific_snr_db=snr(sr,xr),output_rate_specific_snr_db=snr(sr,y),
                     delta_rate_specific_db=snr(sr,y)-snr(sr,xr),
                     common_16k_output_snr_db=snr(s,common),common_16k_delta_db=snr(s,common)-db,
                     filter_ms=float(np.median(times)*1000)))
    write_csv(OUT/'sampling_results.csv',rows)
    return rows
def evaluate():
    frozen=json.loads((ROOT/'frozen_selection.json').read_text())
    assert frozen['protocol_sha256']==sha(ROOT/'protocol.json')
    assert frozen['analysis_sha256']==sha(__file__), 'Analysis changed after selection; rerun develop before any new evaluation.'
    for fid,_ in SPEAKERS: assert frozen['data_sha256'][fid]==sha(ROOT/'data'/f'{fid}.wav')
    rows,cases=run_split(P['test_interval'],P['test_seeds'],'held_out')
    summary=summarize(rows);sel=frozen['selected']
    primary=[r for r in rows if r['method']==sel[r['condition']]]
    assert len(primary)==12
    write_csv(OUT/'test_all_methods.csv',rows);write_csv(OUT/'test_primary.csv',primary)
    write_csv(OUT/'test_summary.csv',summary)
    sampling=sampling_experiment()
    # Keep all test audio at one common gain; float metrics precede PCM export.
    export={}
    for cid,c in cases.items():
        for role,z in [('clean',c['clean']),('noisy',c['noisy']),('filtered',c['outputs'][sel[c['condition']]])]:
            export[cid+'_'+role]=z
    gain=.95/max(np.max(np.abs(x)) for x in export.values())
    for name,z in export.items():
        wavfile.write(AUDIO/(name+'.wav'),FS,np.round(z*gain*32767).astype(np.int16))
    write_csv(OUT/'listening_template.csv',[dict(case_id=r['case_id'],noise_reduction='',speech_clarity='',muffling_or_artifacts='',listener='',notes='') for r in primary])
    # 1. Development comparison plus test-only primary gains.
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    xx=np.arange(len(METHODS)); w=.35
    for i,c in enumerate(CONDS):
        means=[r['mean_delta_db'] for r in frozen['development_summary'] if r['condition']==c]
        axs[0].bar(xx+(i-.5)*w,means,w,label=LABEL[c],color=['#2876aa','#d68432'][i])
    axs[0].set(xticks=xx,xticklabels=['None','Baseline','Band FIR','Notch','Combined'],ylabel='Mean SNR change (dB)',title='Development: choose settings here')
    axs[0].axhline(0,color='black',lw=.6);axs[0].legend(fontsize=8)
    for j,(fid,sp) in enumerate(SPEAKERS):
        for c in CONDS:
            rr=[r for r in primary if r['file_id']==fid and r['condition']==c]
            axs[1].plot([r['nominal_snr_db'] for r in rr],[r['delta_snr_db'] for r in rr],
              marker=['o','s'][j],ls=['-','--'][j],color={'rumble_hum':'#2876aa','white_noise':'#d68432'}[c],label=f'{sp.split()[0]} / {LABEL[c]}')
    axs[1].axhline(0,color='black',lw=.7);axs[1].set(xticks=[0,5,10],xlabel='Input SNR (dB)',ylabel='SNR change (dB)',title='Reserved test: frozen selections')
    axs[1].legend(fontsize=8);fig.suptitle('1  Filter selection and held-out performance',fontsize=15,fontweight='bold')
    figsave(fig,'01_final_performance')
    # 2. Effective frequency responses; FIR delay compensated, notch applied twice.
    fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    ff=np.linspace(0,8000,32001)
    for c,color in zip(CONDS,['#2876aa','#d68432']):
        _,hf=signal.freqz(design_fir(P['candidate_bands'][c]),worN=ff,fs=FS)
        for ax in axs:ax.plot(ff,20*np.log10(np.maximum(abs(hf),1e-6)),label=f"FIR {P['candidate_bands'][c][0]}–{P['candidate_bands'][c][1]} Hz",color=color)
    b,a=signal.iirnotch(60,30,fs=FS);_,hn=signal.freqz(b,a,worN=ff,fs=FS)
    for ax in axs:
        ax.plot(ff,40*np.log10(np.maximum(abs(hn),1e-6)),label='60 Hz notch, forward-backward',color='#178474')
        ax.set(xlabel='Frequency (Hz)',ylabel='Effective gain (dB)',ylim=(-85,3));ax.grid(alpha=.2)
    axs[0].set(xlim=(0,8000),title='Full audio band');axs[1].set(xlim=(0,200),title='Low-frequency detail')
    axs[0].legend(fontsize=8);fig.suptitle('2  What the filters remove',fontsize=15,fontweight='bold')
    figsave(fig,'02_filter_responses')
    # 3. Spectrograms: one successful and one worst-performing test case, chosen transparently after scoring.
    best=max(primary,key=lambda r:r['delta_snr_db']);worst=min(primary,key=lambda r:r['delta_snr_db'])
    examples=[best,worst];fig,axs=plt.subplots(3,2,figsize=(12,7.4),sharex=True,sharey=True,layout='constrained')
    powers=[]
    for r in examples:
        c=cases[r['case_id']]
        for z in [c['clean'],c['noisy'],c['outputs'][sel[c['condition']]]]:
            f,t,p=signal.spectrogram(z,fs=FS,window=signal.windows.hann(512,sym=False),nperseg=512,noverlap=384,nfft=512,scaling='density',mode='psd',detrend=False)
            powers.append((f,t,10*np.log10(np.maximum(p,1e-15))))
    vmax=max(p.max() for _,_,p in powers);vmin=vmax-70
    for col,r in enumerate(examples):
        for row,role in enumerate(['Clean reference','Noisy mixture','Filtered output']):
            f,t,p=powers[col*3+row];im=axs[row,col].pcolormesh(t,f/1000,p,cmap='magma',vmin=vmin,vmax=vmax,shading='auto')
            axs[row,col].set_ylabel(role+'\nFrequency (kHz)');axs[row,col].set_ylim(0,8)
            if row==2:axs[row,col].set_xlabel('Time within held-out excerpt (s)')
        axs[0,col].set_title(f"{'Largest gain' if col==0 else 'Smallest gain'}: {r['speaker'].split()[0]}, {LABEL[r['condition']]}, {r['nominal_snr_db']} dB\nSNR change {r['delta_snr_db']:+.2f} dB",fontsize=11)
    fig.colorbar(im,ax=axs,label='PSD (dB re 1 amplitude²/Hz)',shrink=.85)
    fig.suptitle('3  Noise suppression and speech loss in time–frequency views',fontsize=14,fontweight='bold')
    figsave(fig,'03_final_spectrograms')
    # 4. Separate common-reference sample-rate comparison.
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for i,c in enumerate(CONDS):
        a=[np.mean([r['common_16k_delta_db'] for r in sampling if r['condition']==c and r['fs']==fs]) for fs in [16000,8000]]
        axs[0].bar(np.arange(2)+(i-.5)*.34,a,.34,label=LABEL[c],color=['#2876aa','#d68432'][i])
    axs[0].set(xticks=[0,1],xticklabels=['16 kHz','8 kHz → 16 kHz'],ylabel='Mean SNR change (dB)',title='Common 16 kHz clean reference');axs[0].axhline(0,color='black',lw=.6);axs[0].legend(fontsize=8)
    tm=[np.median([r['filter_ms'] for r in sampling if r['fs']==fs]) for fs in [16000,8000]]
    axs[1].bar(['16 kHz / 513 taps','8 kHz / 257 taps'],tm,color=['#2876aa','#178474'])
    axs[1].set(ylabel='Median filtering time (ms)',title='Five-second clip; resampling excluded')
    fig.suptitle('4  Sampling-rate comparison: fixed 80–3400 Hz passband',fontsize=14,fontweight='bold')
    figsave(fig,'04_sampling_comparison')
    final_summary=[r for r in summary if r['method']==sel[r['condition']]]
    meta=dict(date=P['date'],python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
      matplotlib=matplotlib.__version__,selected=sel,test_summary=final_summary,
      primary_test_mixtures=12,test_filter_outputs=48,development_filter_outputs=48,
      all_rows_per_split=60,playback_gain=float(gain),listening_study_performed=False,
      test_seed_policy='One realization per speaker and condition; scaled across SNR levels, not independent repetitions',
      example_cases={'largest_gain':best['case_id'],'smallest_gain':worst['case_id']},
      spectrogram=dict(window_samples=512,overlap_samples=384,nfft=512,window_ms=32,hop_ms=8,
        bin_spacing_hz=31.25,vmin_db=float(vmin),vmax_db=float(vmax)),
      frozen_selection_sha256=sha(ROOT/'frozen_selection.json'),protocol_sha256=sha(ROOT/'protocol.json'),
      checks=['Exact input SNR','Linearity across speech/noise components','Finite aligned outputs','Unchanged frozen protocol/code/data','12 primary test cases'],
      sampling_summary={c:{str(fs):dict(mean_common_delta_db=float(np.mean([r['common_16k_delta_db'] for r in sampling if r['condition']==c and r['fs']==fs])),mean_input_db=float(np.mean([r['input_rate_specific_snr_db'] for r in sampling if r['condition']==c and r['fs']==fs]))) for fs in [16000,8000]} for c in CONDS},
      median_filter_ms=dict(zip(['16000','8000'],tm)))
    save_json(OUT/'metadata.json',meta)
    print(json.dumps(meta,indent=2))

if __name__=='__main__':
    for folder in [OUT,FIG,AUDIO]:folder.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['develop','evaluate'])
    args=parser.parse_args()
    develop() if args.stage=='develop' else evaluate()
