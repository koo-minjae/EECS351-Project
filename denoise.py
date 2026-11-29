"""Offline WAV denoising with the frozen project filters; no SNR claims without a reference."""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from final_analysis import process, ROOT, FS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--mode',choices=['rumble_hum','white_noise'],required=True,
                   help='Choose the known noise condition; this is not automatic noise detection.')
    a=p.parse_args();fs,x=wavfile.read(a.input)
    if np.issubdtype(x.dtype,np.floating):x=x.astype(float)
    elif x.dtype==np.uint8:x=(x.astype(float)-128)/128
    elif np.issubdtype(x.dtype,np.signedinteger):x=x.astype(float)/(-np.iinfo(x.dtype).min)
    else:raise ValueError('Unsupported WAV sample format')
    if x.ndim==2:x=x.mean(axis=1)
    if not np.all(np.isfinite(x)) or len(x)<fs:raise ValueError('Use at least one second of finite audio')
    if fs!=FS:
        g=math.gcd(fs,FS);x=resample_poly(x,FS//g,fs//g)
    x=x-x.mean()
    choice=json.loads((ROOT/'frozen_selection.json').read_text())['selected'][a.mode]
    y=process(x,a.mode,choice)
    gain=min(1.,.95/max(np.max(np.abs(x)),np.max(np.abs(y)),1e-12))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    reference=a.output.with_name(a.output.stem+'_input_matched.wav')
    if a.output.resolve()==a.input.resolve() or reference.resolve()==a.input.resolve():
        raise ValueError('Choose output paths different from the source')
    for path,z in [(a.output,y),(reference,x)]:
        wavfile.write(path,FS,np.round(z*gain*32767).astype(np.int16))
    print(json.dumps({'output':str(a.output),'matched_input':str(reference),'sample_rate':FS,
      'mono':True,'method':choice,'shared_playback_gain':gain,
      'note':'Offline processing. No clean reference was provided, so no SNR improvement is estimated.'},indent=2))

if __name__=='__main__':main()
