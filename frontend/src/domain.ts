import { Droplets, Scale, Thermometer, Wind } from 'lucide-react'

export const channels = [
  { key: 'temperature', label: 'Temperature', device: 'SHT31', unit: '°C', icon: Thermometer, color: 'orange', bounds: [-40, 125], step: .1 },
  { key: 'humidity', label: 'Humidity', device: 'SHT31', unit: '% RH', icon: Droplets, color: 'blue', bounds: [0, 100], step: .1 },
  { key: 'gas', label: 'Gas reading', device: 'MQ-135', unit: 'ADC', icon: Wind, color: 'purple', bounds: [0, 1023], step: 1 },
  { key: 'weight', label: 'Weight', device: '5 kg load cell + HX711', unit: 'kg', icon: Scale, color: 'green', bounds: [0, 5], step: .01 },
] as const

export type Channel = typeof channels[number]['key']
export type Source = 'demo' | 'upload' | 'camera'
export type Settings = {
  ranges: Record<Channel, [number, number]>
  scenario: 'progression' | 'stable' | 'stress' | 'manual'
  manual: Record<Channel, number>
  hx_zero: number
  hx_factor: number
  hx_range: [number, number]
}
export const defaults: Settings = {
  ranges: { temperature: [2, 8], humidity: [75, 95], gas: [0, 350], weight: [.6, 3.5] },
  scenario: 'progression', manual: { temperature: 5.2, humidity: 86.4, gas: 218, weight: 1.82 },
  hx_zero: 120000, hx_factor: 418000, hx_range: [-8388608, 8388607],
}
export const demoVideo = '/media/produce-input.mp4'
export type Detection = {
  label: string
  confidence: number
  box: [number, number, number, number]
  visual: number
  score: number
  status: 'Fresh' | 'Monitor' | 'Low freshness'
}
export type Frame = {
  time: number
  detections: Detection[]
  sensors: { score: number; hx711: number; hx_within: boolean; channels: Record<Channel, { value: number; within: boolean }> }
}
export type Timeline = { duration: number; frames: Frame[] }

export function timeLabel(seconds: number) {
  const total = Math.max(0, Math.floor(seconds))
  return [Math.floor(total / 60), total % 60].map(value => String(value).padStart(2, '0')).join(':')
}

export function tone(status: Detection['status']) {
  return status === 'Fresh' ? 'good' : status === 'Monitor' ? 'warning' : 'danger'
}

export function frameAt(timeline: Timeline | undefined, time: number) {
  const frames = timeline?.frames
  if (!frames?.length) return undefined
  let low = 0
  let high = frames.length - 1
  while (low < high) {
    const middle = Math.ceil((low + high) / 2)
    if (frames[middle].time <= time) low = middle
    else high = middle - 1
  }
  return frames[low]
}

export async function post<T>(path: string, form: FormData, signal?: AbortSignal): Promise<T> {
  const reply = await fetch('/api/' + path, { method: 'POST', body: form, signal })
  const body = await reply.json()
  if (!reply.ok) {
    throw new Error(typeof body.detail === 'string' ? body.detail : 'Check the input and try again.')
  }
  return body as T
}
