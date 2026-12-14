import { useEffect, useMemo, useState } from 'react'
import { getInspection, inspectionImageUrl, listInspections } from '../lib/api'
import type { InspectionDetail, InspectionSummary } from '../types'
import { Icon } from './Icon'

const PAGE_SIZE = 20

type Props = {
  refreshToken: number
  onNewInspection: () => void
}

function formatDate(value: string): string {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString([], {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  })
}

function formatClassName(value: string): string {
  return value.replaceAll('_', ' ')
}

function HistoryDetail({ inspection }: { inspection: InspectionDetail }) {
  return (
    <>
      <div className="history-detail-header">
        <strong title={inspection.original_filename}>{inspection.original_filename}</strong>
        <span>{formatDate(inspection.created_at)}</span>
      </div>
      <div className="history-detail-image">
        <img
          src={inspectionImageUrl(inspection.annotated_image_url)}
          alt={`Annotated inspection result for ${inspection.original_filename}`}
        />
      </div>
      <div className="history-detections">
        <div className="history-detections-heading">
          <strong>Detections</strong>
          <span>{inspection.detection_count} total · {inspection.model_version}</span>
        </div>
        {inspection.detections.length ? (
          <ul className="detection-list">
            {inspection.detections.map((detection, index) => (
              <li className="detection-row" key={detection.id ?? `${detection.class_id}-${index}`}>
                <span className="detection-class"><i className="detection-swatch" />{formatClassName(detection.class_name)}</span>
                <span className="detection-confidence">{Math.round(detection.confidence * 100)}% confidence</span>
                <span className="detection-box-number">#{index + 1}</span>
              </li>
            ))}
          </ul>
        ) : (
          <div className="no-detections">No defects were found above the confidence threshold used for this inspection.</div>
        )}
      </div>
    </>
  )
}

export function HistoryView({ refreshToken, onNewInspection }: Props) {
  const [items, setItems] = useState<InspectionSummary[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<InspectionDetail | null>(null)
  const [offset, setOffset] = useState(0)
  const [refreshSequence, setRefreshSequence] = useState(0)
  const [search, setSearch] = useState('')
  const [loadingList, setLoadingList] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    listInspections(PAGE_SIZE, offset)
      .then((response) => {
        if (!cancelled) setItems(response.items)
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setItems([])
          setError(caught instanceof Error ? caught.message : 'Could not load inspection history.')
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingList(false)
      })
    return () => { cancelled = true }
  }, [offset, refreshToken, refreshSequence])

  const activeSelectedId = items.some((item) => item.id === selectedId)
    ? selectedId
    : items[0]?.id ?? null

  useEffect(() => {
    if (!activeSelectedId) return undefined
    let cancelled = false
    getInspection(activeSelectedId)
      .then((response) => {
        if (!cancelled) setDetail(response)
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setError(caught instanceof Error ? caught.message : 'Could not load this inspection.')
        }
      })
    return () => { cancelled = true }
  }, [activeSelectedId])

  const handleRefresh = () => {
    setError(null)
    setLoadingList(true)
    setRefreshSequence((value) => value + 1)
  }

  const changePage = (nextOffset: number) => {
    setError(null)
    setLoadingList(true)
    setOffset(nextOffset)
  }

  const selectedDetail = detail?.id === activeSelectedId ? detail : null
  const loadingDetail = Boolean(activeSelectedId && !selectedDetail)

  const visibleItems = useMemo(() => {
    const normalized = search.trim().toLowerCase()
    if (!normalized) return items
    return items.filter((item) => item.original_filename.toLowerCase().includes(normalized))
  }, [items, search])

  return (
    <div className="page-content">
      <div className="page-heading">
        <div>
          <h1>Inspection history</h1>
          <p>Review saved board images and the defect detections recorded for each inspection.</p>
        </div>
        <button className="primary-button" onClick={onNewInspection} type="button">
          <Icon name="scan" />
          New inspection
        </button>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <Icon name="alert" />
          <span>{error}</span>
        </div>
      )}

      <div className="history-toolbar">
        <label className="search-field">
          <Icon name="search" />
          <input
            aria-label="Filter this page by filename"
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Filter this page by filename"
            type="search"
            value={search}
          />
        </label>
        <button
          className="secondary-button compact"
          onClick={handleRefresh}
          type="button"
        >
          <Icon name="refresh" />
          Refresh
        </button>
      </div>

      <div className="history-layout">
        <section className="panel history-list-panel" aria-label="Saved inspections">
          <div className="panel-header">
            <div className="panel-title-group">
              <strong>Saved inspections</strong>
              <span>{items.length ? `Showing ${items.length} records` : 'Records are saved as images are inspected'}</span>
            </div>
            <span className="subtle-label">LATEST FIRST</span>
          </div>

          {loadingList ? (
            <div className="loading-state"><span><i className="spinner" /> Loading history…</span></div>
          ) : visibleItems.length ? (
            <div className="history-list">
              {visibleItems.map((item) => (
                <button
                  className={`history-item ${activeSelectedId === item.id ? 'is-selected' : ''}`}
                  key={item.id}
                  onClick={() => setSelectedId(item.id)}
                  type="button"
                >
                  <span className="history-item-main">
                    <span className="history-file-icon"><Icon name="file-image" /></span>
                    <span className="history-file-copy">
                      <strong title={item.original_filename}>{item.original_filename}</strong>
                      <span>{formatDate(item.created_at)}</span>
                    </span>
                  </span>
                  <span className="history-count"><strong>{item.detection_count}</strong> defects</span>
                </button>
              ))}
            </div>
          ) : (
            <div className="empty-state">
              <span className="empty-state-icon"><Icon name="history" /></span>
              <h2>{search ? 'No matching images' : 'No inspections yet'}</h2>
              <p>{search ? 'Try a different filename.' : 'Run an inspection and its results will be saved here.'}</p>
              {!search && <button className="secondary-button" onClick={onNewInspection} type="button">Start an inspection</button>}
            </div>
          )}

          <div className="history-pagination">
            <span>{items.length ? `${offset + 1}–${offset + items.length} records` : '0 records'}</span>
            <span className="pagination-controls">
                <button aria-label="Previous page" disabled={offset === 0 || loadingList} onClick={() => changePage(Math.max(0, offset - PAGE_SIZE))} type="button">
                <Icon name="arrow-left" />
              </button>
                <button aria-label="Next page" disabled={items.length < PAGE_SIZE || loadingList} onClick={() => changePage(offset + PAGE_SIZE)} type="button">
                <Icon name="arrow-right" />
              </button>
            </span>
          </div>
        </section>

        <section className="panel history-detail-panel" aria-label="Inspection details">
          {loadingDetail ? (
            <div className="loading-state"><span><i className="spinner" /> Loading inspection…</span></div>
          ) : selectedDetail ? (
            <HistoryDetail inspection={selectedDetail} />
          ) : (
            <div className="empty-state">
              <span className="empty-state-icon"><Icon name="image" /></span>
              <h2>Select an inspection</h2>
              <p>Choose a record from the list to view its annotated image and detections.</p>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
