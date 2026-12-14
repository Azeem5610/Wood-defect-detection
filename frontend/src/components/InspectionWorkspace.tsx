import { useEffect, useRef, useState, type CSSProperties, type DragEvent } from 'react'
import { createInspection } from '../lib/api'
import type { PredictionResponse } from '../types'
import { Icon } from './Icon'

type Props = {
  onInspectionSaved: () => void
  onOpenHistory: () => void
}

const MAX_FILE_BYTES = 10 * 1024 * 1024
const ALLOWED_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/bmp'])
const DEFECT_CLASSES = ['dry_knot', 'edge_knot', 'small_knot', 'sound_knot', 'split', 'wave']

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function formatClassName(name: string): string {
  return name.replaceAll('_', ' ')
}

export function InspectionWorkspace({ onInspectionSaved, onOpenHistory }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [confidence, setConfidence] = useState(0.25)
  const [isDragging, setIsDragging] = useState(false)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictionResponse | null>(null)

  useEffect(() => {
    if (!previewUrl) return undefined
    return () => URL.revokeObjectURL(previewUrl)
  }, [previewUrl])

  const selectFile = (candidate?: File) => {
    if (!candidate) return
    const isImage = ALLOWED_TYPES.has(candidate.type) || /\.(jpe?g|png|webp|bmp)$/i.test(candidate.name)
    if (!isImage) {
      setError('Choose a JPG, PNG, WEBP, or BMP image.')
      return
    }
    if (candidate.size > MAX_FILE_BYTES) {
      setError('This image is larger than the 10 MB upload limit.')
      return
    }

    setError(null)
    setResult(null)
    setPreviewUrl(URL.createObjectURL(candidate))
    setFile(candidate)
  }

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragging(false)
    selectFile(event.dataTransfer.files[0])
  }

  const clearFile = () => {
    setFile(null)
    setPreviewUrl(null)
    setResult(null)
    setError(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  const runInspection = async () => {
    if (!file) return
    setIsSubmitting(true)
    setError(null)
    setResult(null)
    try {
      const response = await createInspection(file, confidence)
      setResult(response)
      onInspectionSaved()
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'The inspection could not be completed.')
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <div className="page-content">
      <div className="page-heading">
        <div>
          <h1>Inspect a board</h1>
          <p>Upload a clear image of a wood surface to locate and classify visible defects.</p>
        </div>
        <div className="heading-meta">
          <Icon name="spark" />
          <span>Six defect classes supported</span>
        </div>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <Icon name="alert" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="success-banner" role="status">
          <Icon name="check" />
          <span>Inspection saved to history. Reference: {result.inspection_id.slice(0, 8)}</span>
          <button className="text-button" onClick={onOpenHistory} type="button">View history</button>
        </div>
      )}

      <div className="workspace-grid">
        <section className="panel upload-panel" aria-labelledby="upload-title">
          <div className="panel-header">
            <div className="panel-title-group">
              <strong id="upload-title">Board image</strong>
              <span>Choose one image for this inspection</span>
            </div>
            <span className="subtle-label">STEP 01</span>
          </div>

          <div className="upload-content">
            <input
              ref={inputRef}
              accept="image/jpeg,image/png,image/webp,image/bmp"
              className="visually-hidden"
              onChange={(event) => selectFile(event.target.files?.[0])}
              type="file"
            />
            <div
              className={`drop-zone ${isDragging ? 'is-dragging' : ''} ${previewUrl ? 'has-preview' : ''}`}
              onDragEnter={(event) => {
                event.preventDefault()
                setIsDragging(true)
              }}
              onDragLeave={(event) => {
                if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
                  setIsDragging(false)
                }
              }}
              onDragOver={(event) => event.preventDefault()}
              onDrop={handleDrop}
            >
              {previewUrl && file ? (
                <>
                  <div className="file-preview">
                    <img src={previewUrl} alt={`Preview of ${file.name}`} />
                    <div className="file-preview-label">
                      <strong>{file.name}</strong>
                      <span>{formatBytes(file.size)}</span>
                    </div>
                  </div>
                  <div className="file-actions">
                    <div className="file-name-row">
                      <Icon name="file-image" />
                      <span>{file.name}</span>
                    </div>
                    <button className="text-button" onClick={clearFile} type="button">Remove image</button>
                  </div>
                </>
              ) : (
                <>
                  <div className="upload-icon-wrap"><Icon name="upload" /></div>
                  <h2>Drop an image here</h2>
                  <p>or <button className="text-button" onClick={() => inputRef.current?.click()} type="button">browse files</button> from your device</p>
                  <button className="secondary-button" onClick={() => inputRef.current?.click()} type="button">
                    <Icon name="file-image" />
                    Choose image
                  </button>
                  <span className="file-hint">JPG, PNG, WEBP, or BMP · up to 10 MB</span>
                </>
              )}
            </div>

            <div className="run-footer">
              <span className="privacy-note">
                <Icon name="lock" />
                <span>Images are saved with the inspection record on this system.</span>
              </span>
              <button
                className="primary-button"
                disabled={!file || isSubmitting}
                onClick={() => void runInspection()}
                type="button"
              >
                {isSubmitting ? <span className="spinner" /> : <Icon name="scan" />}
                {isSubmitting ? 'Inspecting…' : 'Run inspection'}
              </button>
            </div>
          </div>
        </section>

        <aside className="panel settings-panel" aria-labelledby="settings-title">
          <div className="panel-header">
            <div className="panel-title-group">
              <strong id="settings-title">Inspection settings</strong>
              <span>Adjust which detections are returned</span>
            </div>
            <span className="subtle-label">STEP 02</span>
          </div>
          <div className="settings-body">
            <div className="setting-block">
              <div className="setting-label-row">
                <label htmlFor="confidence">Confidence threshold</label>
                <span className="setting-value">{confidence.toFixed(2)}</span>
              </div>
              <p className="setting-description">Detections below this confidence are hidden from the result.</p>
              <input
                id="confidence"
                className="confidence-slider"
                max="0.8"
                min="0.1"
                onChange={(event) => setConfidence(Number(event.target.value))}
                style={{ '--range-progress': `${((confidence - 0.1) / 0.7) * 100}%` } as CSSProperties}
                step="0.05"
                type="range"
                value={confidence}
              />
              <div className="range-scale"><span>More detections</span><span>Higher certainty</span></div>
            </div>

            <div className="setting-block model-settings">
              <div className="setting-label-row"><strong>Model details</strong></div>
              <div className="model-detail"><span>Model</span><strong>YOLO26n</strong></div>
              <div className="model-detail"><span>Image size</span><strong>640 px</strong></div>
              <div className="model-detail"><span>Inference</span><strong>Local CPU</strong></div>
            </div>

            <div className="supported-classes">
              <div className="setting-label-row"><strong>Supported classes</strong><span className="setting-value">06</span></div>
              <div className="class-list">
                {DEFECT_CLASSES.map((className) => (
                  <span className="class-chip" key={className}>{formatClassName(className)}</span>
                ))}
              </div>
            </div>
          </div>
        </aside>
      </div>

      {result && (
        <section className="panel result-panel" aria-labelledby="result-title">
          <div className="panel-header">
            <div className="result-heading">
              <Icon name="check" />
              <div className="panel-title-group">
                <strong id="result-title">Inspection result</strong>
                <span>Annotated image and detected defects</span>
              </div>
            </div>
            <span className="subtle-label">SAVED · {new Date(result.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
          </div>
          <div className="result-body">
            <div className="result-image-frame">
              <img
                src={`data:image/jpeg;base64,${result.annotated_image_base64}`}
                alt="Wood board annotated with detected defects"
              />
            </div>
            <div className="result-summary">
              <div className="result-summary-top">
                <strong>{result.detections.length} {result.detections.length === 1 ? 'defect' : 'defects'} detected</strong>
                <span>{result.image_width} × {result.image_height}</span>
              </div>
              {result.detections.length ? (
                <ul className="detection-list">
                  {result.detections.map((detection, index) => (
                    <li className="detection-row" key={`${detection.class_id}-${index}`}>
                      <span className="detection-class"><i className="detection-swatch" />{formatClassName(detection.class_name)}</span>
                      <span className="detection-confidence">{Math.round(detection.confidence * 100)}% confidence</span>
                      <span className="detection-box-number">#{index + 1}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <div className="no-detections">No defects were detected above the selected confidence threshold.</div>
              )}
              <p className="result-footnote">
                Model output is a detection aid. No quality grade or pass/fail decision is applied.
              </p>
            </div>
          </div>
        </section>
      )}
    </div>
  )
}
