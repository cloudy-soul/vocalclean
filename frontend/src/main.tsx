import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import WaveSurfer from 'wavesurfer.js'
import { Activity, AudioLines, Check, ChevronDown, CircleHelp, Download, Headphones, ListFilter, Pause, Play, RotateCcw, SlidersHorizontal, Upload, Volume2, X } from 'lucide-react'
import './style.css'

type Region = {id:string; start:number; end:number; type:'rapid_inhale'|'long_inhale'; score:number}
type Job = {id:string; name:string; duration:number; sample_rate:number; channels:number; subtype:string; detections:Region[]}
const initial = {sensitivity:65, remove_normal_breaths:false, removal_method:'attenuate', attenuation_db:-25, fade_duration_ms:20}
const clock = (seconds:number) => {
  const parts = Math.floor(seconds * 100)
  return [Math.floor(parts / 6000), Math.floor(parts / 100) % 60].map(n => String(n).padStart(2,'0')).join(':') + '.' + String(parts % 100).padStart(2,'0')
}
async function request<T>(url:string, options?:RequestInit):Promise<T> {
  const response = await fetch(url, options)
  if (!response.ok) {
    const failure = await response.json().catch(() => ({}))
    throw new Error(typeof failure.detail === 'string' ? failure.detail : 'The request failed. Please try again.')
  }
  return response.json()
}

function App() {
  const [job, setJob] = useState<Job>()
  const [settings, setSettings] = useState(initial)
  const [overrides, setOverrides] = useState<Record<string,boolean>>({})
  const [selected, setSelected] = useState<string>()
  const [busy, setBusy] = useState('Loading studio demo…')
  const [error, setError] = useState('')
  const [batchResult, setBatchResult] = useState<{url:string; message:string}>()
  const [mode, setMode] = useState<'original'|'cleaned'>('original')
  const [version, setVersion] = useState('')
  const [format, setFormat] = useState('wav')
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [ready, setReady] = useState(false)
  const [help, setHelp] = useState(false)
  const [dragging, setDragging] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const batchPicker = useRef<HTMLInputElement>(null)
  const waveform = useRef<HTMLDivElement>(null)
  const player = useRef<WaveSurfer | null>(null)
  const resumeAt = useRef(0)
  const auditionEnd = useRef<number | null>(null)

  const base = job ? '/api/audio/' + job.id : ''
  const source = base && (mode === 'cleaned' && version ? base + '/download?attachment=false&version=' + version : base + '/original')
  const regions = job?.detections ?? []
  const active = (region:Region) => overrides[region.id] ?? (
    (region.type === 'rapid_inhale' || settings.remove_normal_breaths) &&
    region.score >= .94 - .58 * settings.sensitivity / 100 + (region.type === 'long_inhale' ? .07 : 0)
  )

  useEffect(() => {
    return () => { if (batchResult) URL.revokeObjectURL(batchResult.url) }
  }, [batchResult])

  async function cleanBatch(file:File) {
    setError('')
    setBatchResult(undefined)
    setBusy('Cleaning ZIP recordings automatically…')
    try {
      if (file.size > 256 * 1024 ** 2) throw new Error('ZIP uploads must be 256 MB or smaller.')
      const form = new FormData()
      form.append('file', file)
      const response = await fetch('/api/audio/batch', {method:'POST', body:form})
      if (!response.ok) {
        const failure = await response.json().catch(() => ({}))
        throw new Error(typeof failure.detail === 'string' ? failure.detail : 'The batch could not be processed.')
      }
      const cleaned = Number(response.headers.get('X-Tracks-Cleaned'))
      const skipped = Number(response.headers.get('X-Tracks-Skipped'))
      const url = URL.createObjectURL(await response.blob())
      setBatchResult({url, message:`Cleaned ${cleaned} ${cleaned === 1 ? 'recording' : 'recordings'}.${skipped ? ` Skipped ${skipped}. See skipped-tracks.txt in the ZIP.` : ''}`})
      const link = document.createElement('a')
      link.href = url
      link.download = 'vocalclean-batch.zip'
      link.click()
    } catch (failure) {
      setError((failure as Error).message)
    } finally {
      setBusy('')
    }
  }

  async function load(file?:File) {
    setError('')
    setBusy(file ? 'Analyzing recording…' : 'Loading studio demo…')
    try {
      if (file && file.size > 64 * 1024 ** 2) throw new Error('Audio files must be 64 MB or smaller.')
      const form = new FormData()
      if (file) form.append('file', file)
      const next = await request<Job>(file ? '/api/audio/upload' : '/api/audio/demo', {method:'POST', body:file ? form : undefined})
      resumeAt.current = 0
      setMode('original')
      setVersion('')
      setOverrides({})
      setSelected(undefined)
      setJob(next)
    } catch (failure) {
      setError((failure as Error).message)
    } finally {
      setBusy('')
    }
  }
  useEffect(() => { void load() }, [])

  useEffect(() => {
    if (!waveform.current || !source) return
    setReady(false)
    setPlaying(false)
    auditionEnd.current = null
    const ws = WaveSurfer.create({
      container:waveform.current, url:source, height:165, waveColor:'#a38af5',
      progressColor:'#c5b5ff', cursorColor:'#f3ecff', cursorWidth:1, barWidth:2, barGap:2,
      barRadius:2, normalize:true, dragToSeek:true,
    })
    player.current = ws
    ws.on('ready', duration => {
      ws.setTime(Math.min(resumeAt.current, duration))
      setTime(ws.getCurrentTime())
      setReady(true)
    })
    ws.on('timeupdate', current => {
      if (auditionEnd.current !== null && current >= auditionEnd.current) {
        auditionEnd.current = null
        ws.pause()
      }
      setTime(current)
    })
    ws.on('play', () => setPlaying(true))
    ws.on('pause', () => setPlaying(false))
    ws.on('finish', () => setPlaying(false))
    ws.on('interaction', () => { auditionEnd.current = null })
    ws.on('error', () => setError('Audio playback could not be loaded.'))
    return () => { ws.destroy(); player.current = null }
  }, [source])

  function invalidate() {
    resumeAt.current = player.current?.getCurrentTime() ?? 0
    setMode('original')
    setVersion('')
  }
  function update<K extends keyof typeof initial>(key:K, value:(typeof initial)[K]) {
    invalidate()
    setSettings(previous => ({...previous, [key]:value}))
  }
  async function preview(compare = true) {
    if (!job || busy) return
    setError('')
    setBusy(compare ? 'Rendering cleaned preview…' : 'Preparing export…')
    try {
      let nextVersion = version
      if (!nextVersion) {
        const result = await request<{version:string}>(base + '/process', {
          method:'POST', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({...settings, overrides}),
        })
        nextVersion = result.version
        setVersion(nextVersion)
      }
      if (compare) {
        resumeAt.current = player.current?.getCurrentTime() ?? 0
        setMode('cleaned')
      } else {
        const response = await fetch(base + '/download?version=' + nextVersion + '&format=' + format)
        if (!response.ok) {
          const result = await response.json().catch(() => ({}))
          throw new Error(result.detail || 'The export failed.')
        }
        const url = URL.createObjectURL(await response.blob())
        const link = document.createElement('a')
        link.href = url
        link.download = job.name.replace(/\.[^.]+$/, '') + '-cleaned.' + format
        link.click()
        setTimeout(() => URL.revokeObjectURL(url), 1000)
      }
    } catch (failure) {
      setError((failure as Error).message)
    } finally {
      setBusy('')
    }
  }
  function listen(region:Region) {
    if (!ready || !player.current) return
    setSelected(region.id)
    auditionEnd.current = Math.min(job!.duration, region.end + .13)
    void player.current.play(Math.max(0, region.start - .13)).catch(() => setError('Playback could not start.'))
  }
  function toggle(region:Region) {
    const next = !active(region)
    invalidate()
    setOverrides(previous => ({...previous, [region.id]:next}))
  }
  function playback() {
    auditionEnd.current = null
    void player.current?.playPause().catch(() => setError('Playback could not start.'))
  }

  return <>
    <header className="top"><div className="brand"><div className="logo"><AudioLines size={23}/></div><div>Vocal<span>Clean</span><small>VOCAL STUDIO</small></div></div>
      <div className="top-actions"><button className="icon help" title="Editor help" aria-label="Editor help" onClick={() => setHelp(!help)}><CircleHelp size={20}/></button><button className="button secondary" disabled={!!busy} onClick={() => picker.current?.click()}><Upload size={16}/> Upload audio</button><button className="button secondary batch-button" disabled={!!busy} onClick={() => batchPicker.current?.click()}><Upload size={16}/> Upload ZIP</button></div>
    </header>
    <input ref={picker} type="file" accept=".wav,.mp3,.flac,audio/wav,audio/mpeg,audio/flac" hidden onChange={event => {const file = event.target.files?.[0]; if (file) void load(file); event.target.value = ''}}/>
    <input ref={batchPicker} type="file" accept=".zip,application/zip" hidden onChange={event => {const file = event.target.files?.[0]; if (file) void cleanBatch(file); event.target.value = ''}}/>
    <main onDragOver={event => {event.preventDefault(); if (event.dataTransfer.types.includes('Files')) setDragging(true)}} onDragLeave={event => {if (!event.currentTarget.contains(event.relatedTarget as Node)) setDragging(false)}} onDrop={event => {event.preventDefault(); setDragging(false); const file = event.dataTransfer.files[0]; if (!busy && file) void (/\.zip$/i.test(file.name) ? cleanBatch(file) : load(file))}}>
      <div className="intro"><h1>Breath Cleaner</h1><p>Find and reduce audible inhales in isolated vocals. Upload a ZIP to clean a batch automatically.</p></div>
      {help && <div className="notice"><Headphones size={18}/> Upload a WAV, MP3, or FLAC up to 64 MB and 5 minutes. Audition each candidate, choose what to reduce, then compare and export.<button className="icon" onClick={() => setHelp(false)} aria-label="Close help"><X size={16}/></button></div>}
      {(busy || error || dragging) && <div role={error ? 'alert' : 'status'} className={'notice ' + (error ? 'error' : '')}>{error || (dragging ? 'Drop a vocal recording or ZIP archive.' : busy)}</div>}
      {batchResult && <div className="notice batch-result" role="status"><span>{batchResult.message}</span><a href={batchResult.url} download="vocalclean-batch.zip">Download cleaned ZIP</a></div>}
      <div className="workspace">
        <div className="left">
          <section className="panel wave-panel">
            <div className="panel-head track"><div className="track-icon"><AudioLines size={20}/></div><div><h2>{job?.name ?? 'Vocal recording'}</h2><p>{job ? `${clock(job.duration)}  ·  ${job.sample_rate / 1000} kHz  ·  ${job.channels === 1 ? 'Mono' : 'Stereo'}` : 'Upload audio to begin'}</p></div><div className="segmented" aria-label="Playback source"><button aria-pressed={mode === 'original'} onClick={() => {resumeAt.current = time; setMode('original')}}>Original</button><button disabled={!job || !!busy} aria-pressed={mode === 'cleaned'} onClick={() => void preview()}>Cleaned</button></div></div>
            <div className="wave-body"><div className="ruler">{Array.from({length:7}, (_, i) => <span key={i}>{clock((job?.duration ?? 0) * i / 6).slice(0,5)}</span>)}</div>
              <div className="chart">
                <div ref={waveform} className="waveform"/>
                {job && regions.map(region => <button key={region.id} title={`Audition ${clock(region.start)}`} aria-label={`Audition candidate at ${clock(region.start)}`} className={'region ' + (active(region) ? 'active ' : '') + (selected === region.id ? 'selected' : '')} style={{left:(region.start / job.duration * 100) + '%',width:((region.end-region.start) / job.duration * 100) + '%'}} onClick={() => listen(region)}/>)}
              </div>
            </div>
            <div className="transport"><button className="play-button" aria-label={playing ? 'Pause' : 'Play'} disabled={!ready} onClick={playback}>{playing ? <Pause size={17} fill="currentColor"/> : <Play size={17} fill="currentColor"/>}</button><span className="time">{clock(time)} <span>/ {clock(job?.duration ?? 0)}</span></span><span className="legend"><i/> Breath candidate</span></div>
          </section>
          <section className="panel events">
            <div className="panel-head"><div className="section-icon"><ListFilter size={19}/></div><div><h2>Detected breaths</h2><p>Listen and choose what to reduce.</p></div><span className="count">{regions.length} found</span></div>
            {regions.length ? <div className="table"><div className="table-head"><span>TIME RANGE</span><span>TYPE</span><span>DSP SCORE</span><span>ACTION</span></div>
              {regions.map(region => <div key={region.id} className={'event ' + (selected === region.id ? 'chosen' : '')}><span className="event-time"><button className="audition icon" disabled={!ready} title="Audition region" aria-label={'Audition ' + clock(region.start)} onClick={() => listen(region)}><Play size={13}/></button>{clock(region.start)} – {clock(region.end)}</span><span>{region.type === 'rapid_inhale' ? 'Sharp gasp' : 'Long inhale'}</span><span className="score">{Math.round(100 * region.score)}%</span><button className={'choice ' + (active(region) ? 'reduce' : '')} aria-pressed={active(region)} disabled={!!busy} onClick={() => toggle(region)}>{active(region) && <Check size={13}/>} {active(region) ? 'Reduce' : 'Keep'}</button></div>)}
            </div> : <p className="empty">{job ? 'No breath candidates found in this recording.' : 'Detected regions will appear here.'}</p>}
          </section>
        </div>
        <aside>
          <section className="panel controls">
            <div className="panel-head"><div className="section-icon"><SlidersHorizontal size={19}/></div><div><h2>Processing settings</h2><p>{regions.filter(active).length} regions selected</p></div></div>
            <fieldset disabled={!!busy}><div className="setting"><div className="label"><label htmlFor="sensitivity">Detection sensitivity</label><output>{settings.sensitivity}%</output></div><input id="sensitivity" type="range" min="0" max="100" value={settings.sensitivity} style={{background:`linear-gradient(to right,#a887ff ${settings.sensitivity}%,#332a43 ${settings.sensitivity}%)`}} onChange={event => update('sensitivity', +event.target.value)}/><div className="endpoints"><span>Conservative</span><span>Aggressive</span></div></div>
            <label className="setting switch-row"><span>Include long inhales<small>Also flag drawn-out breaths</small></span><input type="checkbox" role="switch" checked={settings.remove_normal_breaths} onChange={event => update('remove_normal_breaths',event.target.checked)}/></label>
            <div className="setting"><label htmlFor="method">Removal method</label><div className="select"><Volume2 size={16}/><select id="method" value={settings.removal_method} onChange={event => update('removal_method',event.target.value)}><option value="attenuate">Attenuate</option><option value="silence">Silence</option></select><ChevronDown size={15}/></div>
              {settings.removal_method === 'attenuate' && <div className="amount"><label htmlFor="attenuation">Attenuation</label><input id="attenuation" type="range" min="-60" max="-1" value={settings.attenuation_db} onChange={event => update('attenuation_db',+event.target.value)}/><output>{settings.attenuation_db} dB</output></div>}
            </div></fieldset>
            <div className="panel-foot"><button className="text-button" disabled={!!busy} onClick={() => {invalidate(); setSettings(initial); setOverrides({})}}><RotateCcw size={14}/> Reset settings</button></div>
          </section>
          <section className="panel export"><div className="panel-head"><div className="section-icon"><Download size={19}/></div><div><h2>Export audio</h2><p>Download your cleaned recording.</p></div></div>
            <div className="export-body"><label htmlFor="format">File format</label><div className="select"><select id="format" value={format} onChange={event => setFormat(event.target.value)}><option value="wav">WAV · Lossless</option><option value="mp3">MP3 · Compressed</option></select><ChevronDown size={15}/></div>
            <button className="button primary" disabled={!job || !!busy} onClick={() => void preview(false)}><Download size={17}/> Export cleaned audio</button></div>
          </section>
        </aside>
      </div>
      <footer><span><Activity size={15}/> VocalClean Studio</span><span>DSP detection · Review candidates before export</span></footer>
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
