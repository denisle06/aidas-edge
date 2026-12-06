import { useEffect, useRef, useState } from 'react';
import { Alert, Autocomplete, Button, Chip, TextField } from '@mui/material';
import type { Detection } from '../../api/contracts';

export function BrowserCamera({ detections, autoStart }: { detections: Detection[]; autoStart:boolean }) {
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const generation = useRef(0);
  const [active, setActive] = useState(false);
  const [error, setError] = useState('');
  const [device, setDevice] = useState('');
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [starting,setStarting] = useState(false);
  useEffect(() => {
    if (!active) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const abort = new AbortController();
    const canvas = document.createElement('canvas');
    const send = async () => {
      const started = performance.now();
      try {
        const element = video.current;
        if (element?.videoWidth) {
          canvas.width = 640; canvas.height = Math.round(640 * element.videoHeight / element.videoWidth);
          canvas.getContext('2d')?.drawImage(element,0,0,canvas.width,canvas.height);
          const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve,'image/jpeg',0.65));
          if (blob && !stopped) {
            const response = await fetch('/api/camera/browser/frame',{method:'POST',body:blob,headers:{'Content-Type':'image/jpeg'},signal:abort.signal});
            if (!response.ok) throw new Error('Camera frame was rejected by Edge');
          }
        }
      } catch (cause) { if (!stopped) setError(cause instanceof Error ? cause.message : 'Frame upload failed'); }
      // One request at a time; target 20 FPS without queueing old frames.
      if (!stopped) timer = setTimeout(() => void send(),Math.max(0,50-(performance.now()-started)));
    };
    void send();
    return () => { stopped=true; clearTimeout(timer); abort.abort(); };
  },[active]);
  const start = async (chosenDevice = device) => {
    const token = ++generation.current;
    try {
      setError(''); setActive(false);setStarting(true);
      stream.current?.getTracks().forEach((track) => track.stop());
      const captured = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:360},frameRate:{ideal:30,max:30},...(chosenDevice ? {deviceId:{exact:chosenDevice}} : {})},audio:false});
      if (token !== generation.current) {captured.getTracks().forEach((track) => track.stop());return;}
      stream.current = captured;
      setDevices((await navigator.mediaDevices.enumerateDevices()).filter((item) => item.kind === 'videoinput'));
      if (video.current) { video.current.srcObject=captured; await video.current.play(); }
      const response = await fetch('/api/camera/browser/start',{method:'POST'});
      if (!response.ok) throw new Error('Could not enable camera capture on Edge');
      setActive(true);
    } catch (cause) { stream.current?.getTracks().forEach((track) => track.stop()); setError(cause instanceof Error ? cause.message : 'Camera requires localhost or HTTPS and camera permission'); }
    finally {if(token===generation.current) setStarting(false);}
  };
  useEffect(() => {
    if (autoStart) void start();
    return () => {generation.current++;stream.current?.getTracks().forEach((track) => track.stop());};
  },[autoStart]);
  const width = 640;
  const height = video.current?.videoWidth ? Math.round(640 * video.current.videoHeight / video.current.videoWidth) : 360;
  return <>
    <div className="camera-controls">
      <div className="camera-picker">
        <Autocomplete size="small" disableClearable options={[{deviceId:'',label:'Default laptop / external camera'},...devices.map((item,index) => ({deviceId:item.deviceId,label:item.label || `Camera ${index+1}`}))]}
          value={{deviceId:device,label:devices.find((item) => item.deviceId===device)?.label || 'Default laptop / external camera'}}
          isOptionEqualToValue={(a,b) => a.deviceId===b.deviceId} getOptionLabel={(option) => option.label}
          disabled={starting} onChange={(_,option) => {setDevice(option.deviceId);if(active) void start(option.deviceId);}}
          renderInput={(params) => <TextField {...params} label="Camera" helperText="Choose a camera to switch instantly" />} />
      </div>
      <Chip size="small" label={starting ? 'Connecting' : active ? 'Camera live' : 'Camera off'} color={active ? 'success' : 'default'} variant="outlined" />
      <div className="camera-actions">
        <Button size="small" variant={active ? 'outlined' : 'contained'} disabled={starting} onClick={() => void start()}>{starting ? 'Connecting…' : active ? 'Reconnect' : 'Enable camera'}</Button>
        {active && <Button size="small" color="error" onClick={() => {setActive(false);stream.current?.getTracks().forEach((track) => track.stop());}}>Stop</Button>}
      </div>
    </div>
    {error && <Alert severity="error">{error}</Alert>}
    <div style={{position:'relative',background:'#111',minHeight:200}}>
      <video ref={video} autoPlay muted playsInline style={{display:'block',width:'100%'}} />
      {active && <svg viewBox={`0 0 ${width} ${height}`} style={{position:'absolute',inset:0,width:'100%',height:'100%',pointerEvents:'none'}}>
        {detections.map((d,index) => <g key={index}>
          <rect x={d.bbox[0]} y={d.bbox[1]} width={Math.max(0,d.bbox[2]-d.bbox[0])} height={Math.max(0,d.bbox[3]-d.bbox[1])} fill="none" stroke="#47ff88" strokeWidth={2}/>
          <text x={d.bbox[0]} y={Math.max(16,d.bbox[1]-4)} fill="#47ff88" fontSize={16}>{d.class_name} {(100*d.confidence).toFixed(0)}%</text>
        </g>)}
      </svg>}
    </div>
  </>;
}
