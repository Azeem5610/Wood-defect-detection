export type Detection = {
  id?: number
  class_id: number
  class_name: string
  confidence: number
  bbox_normalized: {
    x1: number
    y1: number
    x2: number
    y2: number
  }
}

export type InspectionSummary = {
  id: string
  created_at: string
  original_filename: string
  model_version: string
  confidence_threshold: number
  image_width: number
  image_height: number
  inference_ms: number
  detection_count: number
  original_image_url: string
  annotated_image_url: string
}

export type InspectionDetail = InspectionSummary & {
  detections: Detection[]
}

export type PredictionResponse = {
  filename: string
  inspection_id: string
  created_at: string
  confidence_threshold: number
  image_size: number
  image_width: number
  image_height: number
  inference_ms: number
  detections: Detection[]
  annotated_image_base64: string
}

export type InspectionListResponse = {
  items: InspectionSummary[]
  limit: number
  offset: number
}

export type HealthStatus = {
  status: 'ok' | 'degraded'
  model_path: string
  model_file_found: boolean
  model_loaded: boolean
  database_configured: boolean
  database_connected: boolean
}
