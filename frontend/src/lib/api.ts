import type {
  HealthStatus,
  InspectionDetail,
  InspectionListResponse,
  PredictionResponse,
} from '../types'

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '')

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const payload = (await response.json()) as { detail?: string }
      if (payload.detail) message = payload.detail
    } catch {
      // Keep the status-based message when the response is not JSON.
    }
    throw new Error(message)
  }
  return (await response.json()) as T
}

export async function getHealth(): Promise<HealthStatus> {
  const response = await fetch(`${API_BASE_URL}/health`)
  return parseResponse<HealthStatus>(response)
}

export async function createInspection(
  file: File,
  confidence: number,
): Promise<PredictionResponse> {
  const body = new FormData()
  body.append('file', file)
  body.append('confidence', String(confidence))
  body.append('image_size', '640')

  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    body,
  })
  return parseResponse<PredictionResponse>(response)
}

export async function listInspections(
  limit: number,
  offset: number,
): Promise<InspectionListResponse> {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  const response = await fetch(`${API_BASE_URL}/inspections?${params.toString()}`)
  return parseResponse<InspectionListResponse>(response)
}

export async function getInspection(id: string): Promise<InspectionDetail> {
  const response = await fetch(`${API_BASE_URL}/inspections/${encodeURIComponent(id)}`)
  return parseResponse<InspectionDetail>(response)
}

export function inspectionImageUrl(path: string): string {
  return path.startsWith('http') ? path : `${API_BASE_URL}${path}`
}
