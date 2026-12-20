import { Activity, ArrowDownToLine, ArrowRight, Box, Camera, Check, ChevronRight, CircleHelp, Cpu, Crosshair, FileVideo, Focus, Leaf, Maximize, Pause, Play, Radio, ScanLine, Settings2, Upload, Video, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { CSSProperties, FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { channels, defaults, demoVideo, frameAt, post, timeLabel, tone } from './domain'
import type { Channel, Detection, Frame, Settings, Source, Timeline } from './domain'
import './styles.css'

const sourceNames: Record<Source, string> = { demo: 'Sample video', upload: 'Uploaded video', camera: 'Live camera' }

type Session = {
  source: Source
  url: string
  name: string
  modelId: string
  modelName: string
  settings: Settings
  timeline?: Timeline
  stream?: MediaStream
}
const initialSession: Session = {
  source: 'demo', url: demoVideo, name: 'Produce inspection demo',
  modelId: 'bundled', modelName: 'YOLOv8n', settings: defaults,
}

function App() {
  const [session, setSession] = useState(initialSession)
  const [settings, setSettings] = useState(defaults)
  const [source, setSource] = useState<Source>('demo')
  const [uploadedVideo, setUploadedVideo] = useState<File>()
  const [customModel, setCustomModel] = useState(false)
  const [model, setModel] = useState<File>()
  const [weights, setWeights] = useState<File>()
  const [labels, setLabels] = useState('')
  const [time, setTime] = useState(0)
  const [aspect, setAspect] = useState(1.6)
  const [playing, setPlaying] = useState(false)
  const [cameraFrame, setCameraFrame] = useState<Frame>()
  const [boxes, setBoxes] = useState(true)
  const [busy, setBusy] = useState('Analyzing sample video…')
  const [error, setError] = useState('')
  const [confirmation, setConfirmation] = useState('')
  const [section, setSection] = useState('overview')
  const [selected, setSelected] = useState(0)
  const [demoOpen, setDemoOpen] = useState(false)
  const [history, setHistory] = useState<{ stamp: string; source: string; model: string; scenario: string }[]>([])
  const player = useRef<HTMLVideoElement>(null)
  const cameraPreview = useRef<HTMLCanvasElement>(null)
  const stage = useRef<HTMLDivElement>(null)
  const demoDialog = useRef<HTMLDialogElement>(null)
  const registeredModel = useRef<{ model: File; weights?: File; labels: string; id: string } | undefined>(undefined)
  const activeStream = useRef<MediaStream | undefined>(undefined)
  const videoUrl = useRef<string | undefined>(undefined)
  const busyRef = useRef(true)

  useEffect(() => {
    const controller = new AbortController()
    const body = new FormData()
    body.set('settings', JSON.stringify(defaults))
    post<Timeline>('analyze', body, controller.signal).then(timeline => {
      setSession({ ...initialSession, timeline })
    }).catch(reason => {
      if (!controller.signal.aborted) setError(reason.message)
    }).finally(() => {
      if (!controller.signal.aborted) {
        busyRef.current = false
        setBusy('')
      }
    })
    return () => controller.abort()
  }, [])

  useEffect(() => () => {
    activeStream.current?.getTracks().forEach(track => track.stop())
    if (videoUrl.current) URL.revokeObjectURL(videoUrl.current)
  }, [])

  useEffect(() => {
    const video = player.current
    if (!session.stream || !video) return
    const controller = new AbortController()
    let timer = 0
    let animation = 0
    const started = performance.now()
    video.srcObject = session.stream
    video.play().catch(reason => setError(reason.message))
    const preview = cameraPreview.current
    const previewContext = preview?.getContext('2d')
    function drawPreview() {
      if (preview && previewContext && video && video.readyState >= 2) {
        const width = Math.min(video.videoWidth, 960)
        const height = Math.round(video.videoHeight * width / video.videoWidth)
        if (width && height) {
          if (preview.width !== width || preview.height !== height) {
            preview.width = width
            preview.height = height
          }
          previewContext.drawImage(video, 0, 0, width, height)
        }
      }
      animation = requestAnimationFrame(drawPreview)
    }
    animation = requestAnimationFrame(drawPreview)
    async function capture() {
      if (controller.signal.aborted) return
      if (video && video.readyState >= 2) {
        const canvas = document.createElement('canvas')
        canvas.width = Math.min(video.videoWidth, 960)
        canvas.height = Math.round(video.videoHeight * canvas.width / video.videoWidth)
        canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height)
        const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', .85))
        if (blob && !controller.signal.aborted) {
          const body = new FormData()
          body.set('image', blob, 'frame.jpg')
          body.set('settings', JSON.stringify(session.settings))
          body.set('model_id', session.modelId)
          const elapsed = Math.min((performance.now() - started) / 1000, 86400)
          body.set('elapsed', String(elapsed))
          try {
            const frame = await post<Frame>('frame', body, controller.signal)
            if (!controller.signal.aborted) {
              setCameraFrame(frame)
              setTime(elapsed)
              setError('')
            }
          } catch (reason) {
            if (!controller.signal.aborted) setError((reason as Error).message)
          }
        }
      }
      if (!controller.signal.aborted) timer = window.setTimeout(capture, 800)
    }
    capture()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
      cancelAnimationFrame(animation)
      video.srcObject = null
    }
  }, [session])

  useEffect(() => {
    if (demoOpen) demoDialog.current?.showModal()
    else demoDialog.current?.close()
  }, [demoOpen])

  const frame = session.source === 'camera' ? cameraFrame : frameAt(session.timeline, time)
  const detections = frame?.detections ?? []
  const current = detections[selected] ?? detections[0]
  const duration = session.timeline?.duration ?? (session.source === 'demo' ? 24 : 0)
  const inRange = frame ? channels.filter(channel => frame.sensors.channels[channel.key].within).length : undefined

  function navigate(target: string) {
    setSection(target)
    document.getElementById(target)?.scrollIntoView({ behavior: 'smooth' })
  }

  async function apply(event: FormEvent) {
    event.preventDefault()
    if (busyRef.current) return
    setError('')
    setConfirmation('')
    if (source === 'upload' && !uploadedVideo) {
      setError('Choose an input video.')
      return
    }
    if (customModel && !model) {
      setError('Choose a model file.')
      return
    }
    if (customModel && model?.name.toLowerCase().endsWith('.xml') && !weights) {
      setError('Choose the matching OpenVINO BIN file.')
      return
    }
    if (channels.some(({ key }) => !(settings.ranges[key][0] < settings.ranges[key][1]))) {
      setError('Set a minimum below the maximum for each sensor.')
      return
    }
    if (settings.hx_range[0] >= settings.hx_range[1] || settings.hx_zero + settings.hx_factor * 5 > 8388607) {
      setError('Use an increasing HX711 range and calibration within signed 24-bit counts.')
      return
    }
    busyRef.current = true
    setBusy(customModel ? 'Loading detector…' : 'Applying settings…')
    let stream: MediaStream | undefined
    try {
      let modelId = 'bundled'
      let modelName = 'YOLOv8n'
      if (customModel && model) {
        const previous = registeredModel.current
        if (previous && previous.model === model && previous.weights === weights && previous.labels === labels) {
          modelId = previous.id
        } else {
          const form = new FormData()
          form.set('model', model)
          if (model.name.toLowerCase().endsWith('.xml') && weights) form.set('weights', weights)
          form.set('labels', labels)
          const response = await post<{ id: string }>('model', form)
          modelId = response.id
          registeredModel.current = { model, weights, labels, id: modelId }
        }
        modelName = model.name
      }
      const next: Session = {
        source, url: demoVideo, modelId, modelName, settings,
        name: source === 'camera' ? 'Device camera' : source === 'upload' ? uploadedVideo!.name : initialSession.name,
      }
      if (source === 'camera') {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error('Live camera requires localhost or HTTPS.')
        setBusy('Waiting for camera access…')
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false })
        next.stream = stream
        next.url = ''
      } else {
        setBusy('Analyzing video…')
        const form = new FormData()
        form.set('model_id', modelId)
        form.set('settings', JSON.stringify(settings))
        if (source === 'upload' && uploadedVideo) form.set('video', uploadedVideo)
        next.timeline = await post<Timeline>('analyze', form)
        if (source === 'upload' && uploadedVideo) next.url = URL.createObjectURL(uploadedVideo)
      }
      player.current?.pause()
      if (player.current && session.source !== 'camera' && duration) player.current.currentTime = 0
      activeStream.current?.getTracks().forEach(track => track.stop())
      if (videoUrl.current) URL.revokeObjectURL(videoUrl.current)
      activeStream.current = stream
      videoUrl.current = next.url.startsWith('blob:') ? next.url : undefined
      setCameraFrame(undefined)
      setSession(next)
      setTime(0)
      setSelected(0)
      setPlaying(source === 'camera')
      setHistory(entries => [{ stamp: new Date().toLocaleTimeString(), source: next.name, model: modelName, scenario: scenarioNames[settings.scenario] }, ...entries])
      setConfirmation('Configuration applied.')
      navigate('overview')
    } catch (reason) {
      stream?.getTracks().forEach(track => track.stop())
      const message = (reason as Error).message
      if (message.includes('expired')) registeredModel.current = undefined
      setError(message)
    } finally {
      setBusy('')
      busyRef.current = false
    }
  }

  function togglePlay() {
    const video = player.current
    if (!video || session.source === 'camera') return
    if (video.paused) video.play().catch(reason => setError(reason.message))
    else video.pause()
  }

  function stopCamera() {
    activeStream.current?.getTracks().forEach(track => track.stop())
    activeStream.current = undefined
    setSession(previous => ({ ...previous, stream: undefined }))
    setPlaying(false)
  }

  const rangeStyle = { '--progress': (duration ? time / duration * 100 : 0) + '%' } as CSSProperties

  return <div className="app">
    <aside className="sidebar">
      <a className="brand" href="#overview" onClick={event => { event.preventDefault(); navigate('overview') }}>
        <span className="brand-icon"><ScanLine size={19} /><Leaf size={13} /></span>
        <span>FreshScope<small>QUALITY MONITOR</small></span>
      </a>
      <div className="nav-label">WORKSPACE</div>
      <nav aria-label="Workspace">
        <button className={section === 'overview' ? 'active' : ''} onClick={() => navigate('overview')}><Activity size={17} /> Live overview</button>
        <button className={section === 'configuration' ? 'active' : ''} onClick={() => navigate('configuration')}><Settings2 size={17} /> Configuration</button>
        <button className={section === 'session-log' ? 'active' : ''} onClick={() => navigate('session-log')}><Box size={17} /> Session log</button>
      </nav>
      <div className="sidebar-bottom">
        <button className="help" onClick={() => { player.current?.pause(); setDemoOpen(true) }}><CircleHelp size={17} /> Simulation walkthrough</button>
        <div className="engine"><span className="engine-icon"><Cpu size={17} /></span><span><strong>OpenVINO</strong><small>CPU inference</small></span><i /></div>
      </div>
    </aside>

    <div className="workspace" id="overview">
      <header className="topbar">
        <div className="breadcrumb">Workspace <ChevronRight size={14} /> <strong>Freshness monitor</strong></div>
        <span className="mode"><i /> Simulation mode</span>
      </header>

      <main>
        <div className="page-heading">
          <div><h1>Freshness monitor</h1><p>Inspect produce with computer vision and simulated sensor readings.</p></div>
          <div className="heading-actions">
            <button className="button secondary" onClick={() => { player.current?.pause(); setDemoOpen(true) }}><Play size={15} /> Watch simulation</button>
            <button className="button primary" onClick={() => navigate('configuration')}><Settings2 size={16} /> Configure</button>
          </div>
        </div>

        {error && <div role="alert" className="notice error">{error}<button aria-label="Dismiss error" onClick={() => setError('')}><X size={16} /></button></div>}
        {(busy || confirmation) && <div role="status" className={'notice ' + (busy ? 'pending' : 'success')}>{busy ? <span className="spinner" /> : <Check size={16} />}{busy || confirmation}
          {!busy && <button aria-label="Dismiss confirmation" onClick={() => setConfirmation('')}><X size={16} /></button>}
        </div>}

        <div className="monitor-grid">
          <section className="card feed-card" aria-labelledby="feed-title">
            <div className="card-heading">
              <div className="heading-icon"><Video size={19} /></div>
              <div><h2 id="feed-title">Video feed</h2><p>{session.name}</p></div>
              <span className="pill feed-mode"><i /> {session.source === 'camera' && !session.stream ? 'Camera off' : sourceNames[session.source]}</span>
            </div>
            <div className="feed-content">
              <div className="stage" ref={stage}>
                <div className="camera-image" style={{ '--ratio': aspect } as CSSProperties}>
                  <video key={session.source} ref={player} className={session.source === 'camera' ? 'capture-source' : undefined} src={session.url || undefined} poster={session.source === 'demo' ? '/media/produce-poster.jpg' : undefined}
                    muted playsInline preload="auto" aria-label="Monitoring input video" onLoadedMetadata={event => {
                      const video = event.currentTarget
                      if (video.videoHeight) setAspect(video.videoWidth / video.videoHeight)
                    }}
                    onTimeUpdate={event => { if (session.source !== 'camera') setTime(event.currentTarget.currentTime) }}
                    onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
                    onError={() => setError('The browser could not play this input. Try an H.264 MP4 or WebM video.')} />
                  {session.source === 'camera' && <canvas className="camera-preview" ref={cameraPreview} aria-label="Camera preview" />}
                  {boxes && detections.map((item, index) => {
                    if (index >= 5 && current !== item) return null
                    const [left, top, width, height] = item.box
                    return <button key={index} type="button" className={'detection-box ' + tone(item.status) + (current === item ? ' selected' : '')}
                      style={{ left: left * 100 + '%', top: top * 100 + '%', width: width * 100 + '%', height: height * 100 + '%' }}
                      onClick={() => setSelected(index)} aria-label={'Inspect ' + item.label + ' ' + (index + 1)}>
                      <span>{item.label} {Math.round(item.confidence * 100)}%</span>
                    </button>
                  })}
                </div>
                <span className="camera-tag"><span /> {session.source === 'camera' ? 'CAM 01' : 'INPUT 01'}</span>
                <button className="overlay-toggle" aria-label="Toggle detection boxes" aria-pressed={boxes} title="Toggle detection boxes" onClick={() => setBoxes(!boxes)}><Focus size={17} /></button>
              </div>
              <div className="playback">
                {session.source === 'camera' ? <>
                  <Radio size={17} /><span className="video-time">{session.stream ? 'Live capture' : 'Capture stopped'} · {timeLabel(time)}</span>
                  {session.stream && <button className="button secondary stop" onClick={stopCamera}>Stop camera</button>}
                </> : <>
                  <button className="play-button" onClick={togglePlay} disabled={Boolean(busy)} aria-label={playing ? 'Pause video' : 'Play video'}>{playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}</button>
                  <span className="video-time">{timeLabel(time)}</span>
                  <input className="seek" type="range" aria-label="Video position" min={0} max={duration || 1} step={0.05} value={Math.min(time, duration)} style={rangeStyle}
                    onChange={event => { const next = Number(event.target.value); if (player.current) player.current.currentTime = next; setTime(next) }} />
                  <span className="video-time">{timeLabel(duration)}</span>
                </>}
                <button className="icon-button" aria-label="Fullscreen video" title="Fullscreen video" onClick={() => stage.current?.requestFullscreen?.().catch(() => setError('Fullscreen is unavailable in this browser.'))}><Maximize size={17} /></button>
              </div>
            </div>
            <div className="feed-footer"><span><Crosshair size={15} /> {detections.length} {detections.length === 1 ? 'object' : 'objects'} detected</span><span><Cpu size={15} /> <span className="truncate">{session.modelName} · OpenVINO</span></span></div>
          </section>

          <section className="card freshness" aria-labelledby="freshness-title">
            <div className="card-heading">
              <div className="heading-icon"><Leaf size={19} /></div>
              <div><h2 id="freshness-title">Freshness assessment</h2><p>Vision and sensor estimate</p></div>
            </div>
            <div className="assessment">
              <Score item={current} />
              <div className="result-name">
                <strong>{current?.label || (busy ? 'Analyzing input' : 'No food detected')}</strong>
                {current && <span className={'pill ' + tone(current.status)}><i /> {current.status}</span>}
              </div>
              <div className="signals">
                <div><span><ScanLine size={15} /> Visual condition <small>55%</small></span><strong>{current ? current.visual.toFixed(0) + '%' : '—'}</strong></div>
                <div><span><Activity size={15} /> Sensor conditions <small>45%</small></span><strong>{frame ? frame.sensors.score.toFixed(0) + '%' : '—'}</strong></div>
              </div>
            </div>
            <div className="assessment-footer">
              {detections.length > 1 ? <label>Detected item <select value={detections[selected] ? selected : 0} onChange={event => setSelected(Number(event.target.value))}>
                {detections.map((item, index) => <option key={index} value={index}>{item.label} {index + 1}</option>)}
              </select></label> : <span>{current ? Math.round(current.confidence * 100) + '% detection confidence' : 'Awaiting a supported detection'}</span>}
            </div>
          </section>
        </div>

        <section className="telemetry" aria-labelledby="telemetry-title">
          <div className="section-heading"><div><h2 id="telemetry-title">Sensor readings</h2><p>Simulated measurements compared with your configured ranges.</p></div><span className="pill neutral"><Radio size={13} /> {inRange === undefined ? 'Awaiting data' : inRange + ' of 4 within range'}</span></div>
          <div className="sensor-grid">
            {channels.map(channel => {
              const state = frame?.sensors.channels[channel.key]
              const [min, max] = session.settings.ranges[channel.key]
              const Icon = channel.icon
              const metric = state?.value
              const chart = session.timeline?.frames.filter(reading => reading.time <= time).slice(-26).map(reading => reading.sensors.channels[channel.key].value) ?? []
              return <article className="card sensor" key={channel.key}>
                <div className="sensor-head"><span className={'sensor-icon ' + channel.color}><Icon size={18} /></span><span className={'sensor-state ' + (state && !state.within ? 'warning' : '')}><i /> {state ? state.within ? 'In range' : 'Out of range' : 'No reading'}</span></div>
                <h3>{channel.label}</h3>
                <div className="measurement">{metric === undefined ? '—' : metric.toFixed(channel.key === 'gas' ? 0 : channel.key === 'weight' ? 2 : 1)} <span>{channel.unit}</span></div>
                {chart.length > 1 && <Sparkline values={chart} label={channel.label + ' trend'} />}
                <p className="range-display">Range {min}–{max} {channel.unit}</p>
                <div className="device">{channel.device}{channel.key === 'weight' && frame ? ' · ' + frame.sensors.hx711.toLocaleString() + ' counts' + (frame.sensors.hx_within ? '' : ' (outside HX711 range)') : ''}</div>
              </article>
            })}
          </div>
        </section>

        <section className="configuration" id="configuration">
          <div className="section-heading"><div><h2>Configuration</h2><p>Choose a source and model, then apply your sensor settings.</p></div></div>
          <form onSubmit={apply} className="card config-card">
            <fieldset disabled={Boolean(busy)} className="settings-columns">
              <div>
                <h3><Camera size={17} /> Video source</h3>
                <label>Input<select value={source} onChange={event => setSource(event.target.value as Source)}>
                  <option value="demo">Sample video</option><option value="upload">Upload video</option><option value="camera">Live camera</option>
                </select></label>
                {source === 'upload' && <label className="file-field"><FileVideo size={15} /> Video file<input type="file" accept="video/*,.m4v" onChange={event => setUploadedVideo(event.target.files?.[0])} /></label>}
                {source === 'upload' && <p className="field-note">Recommended H.264 MP4 or WebM. Up to 3 minutes and 100 MB.</p>}
                {source === 'camera' && <p className="field-note">Your browser will ask for camera access when you apply the settings.</p>}
                <h3><Cpu size={17} /> Detection model</h3>
                <label>Model<select value={customModel ? 'custom' : 'bundled'} onChange={event => setCustomModel(event.target.value === 'custom')}>
                  <option value="bundled">Bundled YOLOv8n</option><option value="custom">Upload a YOLO detector</option>
                </select></label>
                {customModel && <>
                  <label className="file-field"><Upload size={15} /> ONNX or OpenVINO XML<input type="file" accept=".onnx,.xml" onChange={event => { setModel(event.target.files?.[0]); setWeights(undefined) }} /></label>
                  {model?.name.toLowerCase().endsWith('.xml') && <label className="file-field">Matching OpenVINO BIN<input type="file" accept=".bin" onChange={event => setWeights(event.target.files?.[0])} /></label>}
                  <label>Class labels <textarea rows={3} value={labels} onChange={event => setLabels(event.target.value)} placeholder={'fresh apple\nrotten apple'} /></label>
                  <p className="field-note">One label per line in model class order. Leave blank for standard COCO.</p>
                </>}
              </div>
              <div>
                <h3><Activity size={17} /> Sensor simulation</h3>
                <label>Profile<select value={settings.scenario} onChange={event => setSettings({ ...settings, scenario: event.target.value as Settings['scenario'] })}>
                  {Object.entries(scenarioNames).map(([value, label]) => <option value={value} key={value}>{label}</option>)}
                </select></label>
                <div className="range-table">
                  <div className="range-row table-heading"><span>Measurement</span><span>Minimum</span><span>Maximum</span></div>
                  {channels.map(channel => <div key={channel.key} className="range-row">
                    <span>{channel.label} <small>{channel.unit}</small></span>
                    {[0, 1].map(index => <input key={index} required type="number" step={channel.step} min={channel.bounds[0]} max={channel.bounds[1]}
                      aria-label={channel.label + (index ? ' maximum' : ' minimum')} value={Number.isNaN(settings.ranges[channel.key][index]) ? '' : settings.ranges[channel.key][index]}
                      onChange={event => {
                        const updated = [...settings.ranges[channel.key]] as Settings['ranges'][Channel]
                        updated[index] = event.target.valueAsNumber
                        setSettings({ ...settings, ranges: { ...settings.ranges, [channel.key]: updated } })
                      }} />)}
                  </div>)}
                </div>
                {settings.scenario === 'manual' && <div className="manual-readings">
                  {channels.map(channel => <label key={channel.key}>{channel.label} ({channel.unit})
                    <input required type="number" step={channel.step} min={channel.bounds[0]} max={channel.bounds[1]}
                      value={Number.isNaN(settings.manual[channel.key]) ? '' : settings.manual[channel.key]}
                      onChange={event => setSettings({ ...settings, manual: { ...settings.manual, [channel.key]: event.target.valueAsNumber } })} />
                  </label>)}
                </div>}
                <details className="calibration"><summary>HX711 calibration and raw range</summary><div>
                  <label>Zero offset (counts)<input required type="number" min={-8388608} max={8388607} value={Number.isNaN(settings.hx_zero) ? '' : settings.hx_zero} onChange={event => setSettings({ ...settings, hx_zero: event.target.valueAsNumber })} /></label>
                  <label>Scale (counts/kg)<input required type="number" min={1} max={1000000} value={Number.isNaN(settings.hx_factor) ? '' : settings.hx_factor} onChange={event => setSettings({ ...settings, hx_factor: event.target.valueAsNumber })} /></label>
                  {[0, 1].map(index => <label key={index}>{index ? 'Maximum' : 'Minimum'} raw counts<input required type="number" min={-8388608} max={8388607}
                    value={Number.isNaN(settings.hx_range[index]) ? '' : settings.hx_range[index]}
                    onChange={event => {
                      const range = [...settings.hx_range] as Settings['hx_range']
                      range[index] = event.target.valueAsNumber
                      setSettings({ ...settings, hx_range: range })
                    }} /></label>)}
                </div></details>
              </div>
            </fieldset>
            <div className="config-footer">
              {error && <span className="form-error">{error}</span>}
              <button type="submit" className="button primary" disabled={Boolean(busy)}>{busy ? <span className="spinner" /> : <ArrowRight size={17} />} Apply configuration</button>
            </div>
          </form>
        </section>

        <section className="session-log" id="session-log">
          <div className="section-heading"><div><h2>Session log</h2><p>Configurations applied during this browser session.</p></div></div>
          <div className="card log">
            {history.length ? <div className="log-scroll"><table><thead><tr><th>Time</th><th>Source</th><th>Model</th><th>Simulation profile</th></tr></thead><tbody>
              {history.map((row, index) => <tr key={index}><td>{row.stamp}</td><td>{row.source}</td><td>{row.model}</td><td>{row.scenario}</td></tr>)}
            </tbody></table></div> : <p>No configurations applied yet.</p>}
          </div>
        </section>
        <footer className="footer">Freshness estimates are for simulation and demonstration. Food safety requires separate verification.</footer>
      </main>
    </div>
    <dialog ref={demoDialog} className="demo" onClose={() => setDemoOpen(false)}>
      <div className="demo-heading"><h2>Simulation walkthrough</h2><button className="icon-button" onClick={() => setDemoOpen(false)} aria-label="Close walkthrough"><X size={23} /></button></div>
      {demoOpen && <video src="/media/freshscope-simulation.mp4" controls autoPlay playsInline aria-label="Full simulation walkthrough" />}
      <div className="demo-footer"><a className="button secondary" href="/media/freshscope-simulation.mp4" download><ArrowDownToLine size={16} /> Download MP4</a></div>
    </dialog>
  </div>
}

const scenarioNames: Record<Settings['scenario'], string> = {
  progression: 'Gradual deterioration',
  stable: 'Stable storage',
  stress: 'Storage stress',
  manual: 'Manual readings',
}

function Score({ item }: { item?: Detection }) {
  const circumference = 2 * Math.PI * 66
  return <div className={'score ' + (item ? tone(item.status) : '')}>
    <svg viewBox="0 0 150 150" aria-hidden="true">
      <circle className="score-track" cx="75" cy="75" r="66" />
      {item && <circle className="score-progress" cx="75" cy="75" r="66" strokeDasharray={circumference} strokeDashoffset={circumference * (1 - item.score / 100)} transform="rotate(-90 75 75)" />}
    </svg>
    <div className="score-text"><div>{item?.score ?? '—'} <span>{item && '/ 100'}</span></div><small>Freshness score</small></div>
  </div>
}

function Sparkline({ values, label }: { values: number[]; label: string }) {
  const min = Math.min(...values)
  const max = Math.max(...values)
  const points = values.map((value, index) => (index / (values.length - 1) * 66) + ',' + (19 - (value - min) / ((max - min) || 1) * 16)).join(' ')
  return <svg className="sparkline" viewBox="0 0 68 23" role="img" aria-label={label}><polyline points={points} /></svg>
}

createRoot(document.getElementById('root')!).render(<App />)
