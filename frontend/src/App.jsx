import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";

const API = "/api";
const HISTORY_KEY = "zcmc-inference-history";
const HISTORY_MAX = 10;

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.slice(0, HISTORY_MAX) : [];
  } catch {
    return [];
  }
}

function persistHistory(items) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, HISTORY_MAX)));
  } catch {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 5)));
    } catch {
      /* storage full — keep in-memory only */
    }
  }
}

function formatHistoryTime(iso) {
  return new Date(iso).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function buildHistoryEntry(data, fileName) {
  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    imageName: data.image_name || fileName || "upload",
    overallAdequacy: data.overall_adequacy,
    clusterCount: data.clusters?.length ?? 0,
    totalCellsRaw: data.total_cells_raw ?? null,
    totalCellsFiltered: data.total_cells_filtered ?? null,
    clusters: (data.clusters ?? []).map((c) => ({
      cluster_id: c.cluster_id,
      cell_count: c.cell_count,
      adequacy: c.adequacy,
      confidence: c.confidence ?? null,
    })),
    annotated: data.annotated,
    createdAt: new Date().toISOString(),
  };
}

function ViewIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="12" cy="12" r="3" stroke="currentColor" strokeWidth="2" />
    </svg>
  );
}

function HistoryRunDetails({ item }) {
  const clusters = item.clusters ?? [];
  const hasCellStats =
    item.totalCellsRaw != null || item.totalCellsFiltered != null;

  return (
    <div className="history-detail-panel">
      <div className="history-detail-stats">
        <div>
          <span className="history-detail-stat-val">{item.clusterCount}</span>
          <span className="history-detail-stat-label">Clusters</span>
        </div>
        {hasCellStats && (
          <>
            <div>
              <span className="history-detail-stat-val">{item.totalCellsRaw ?? "—"}</span>
              <span className="history-detail-stat-label">Cells (raw)</span>
            </div>
            <div>
              <span className="history-detail-stat-val">{item.totalCellsFiltered ?? "—"}</span>
              <span className="history-detail-stat-label">Cells (filt.)</span>
            </div>
          </>
        )}
      </div>
      <span
        className={`tag history-detail-overall ${
          item.overallAdequacy === "ADEQUATE" ? "tag-ok" : "tag-bad"
        }`}
      >
        Overall: {item.overallAdequacy}
      </span>
      {clusters.length > 0 ? (
        <div className="table-wrap">
          <table className="history-detail-table">
          <thead>
            <tr>
              <th>Cluster</th>
              <th>Cells</th>
              <th>Adequacy</th>
            </tr>
          </thead>
          <tbody>
            {clusters.map((c) => (
              <tr
                key={c.cluster_id}
                className={c.adequacy === "ADEQUATE" ? "row-ok" : "row-bad"}
              >
                <td>C{c.cluster_id}</td>
                <td>{c.cell_count}</td>
                <td>
                  <span
                    className={`tag ${c.adequacy === "ADEQUATE" ? "tag-ok" : "tag-bad"}`}
                  >
                    {c.adequacy}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
          </table>
        </div>
      ) : (
        <p className="history-detail-empty">No cluster details saved for this run.</p>
      )}
    </div>
  );
}

function HistoryDetailModal({ item, onClose }) {
  return (
    <div className="history-modal-backdrop" onClick={onClose}>
      <div
        className="history-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="history-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="history-modal-header">
          <div>
            <h3 id="history-modal-title">{item.imageName}</h3>
            <time dateTime={item.createdAt}>{formatHistoryTime(item.createdAt)}</time>
          </div>
          <button
            type="button"
            className="history-modal-close"
            aria-label="Close details"
            onClick={onClose}
          >
            ×
          </button>
        </header>
        <div className="history-modal-body">
          <figure className="history-modal-figure">
            <img
              src={`data:image/jpeg;base64,${item.annotated}`}
              alt={`Annotated: ${item.imageName}`}
            />
          </figure>
          <HistoryRunDetails item={item} />
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const fileInputRef = useRef(null);
  const [health, setHealth] = useState(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [confCluster, setConfCluster] = useState(0.2);
  const [confCell, setConfCell] = useState(0.1);
  const [iou, setIou] = useState(0.4);
  const [expandPx, setExpandPx] = useState(10);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState(loadHistory);
  const [activeTab, setActiveTab] = useState("results");
  const [viewingHistoryId, setViewingHistoryId] = useState(null);
  const [toast, setToast] = useState(null);

  const showToast = useCallback((message, isError = false) => {
    setToast({ message, isError });
    setTimeout(() => setToast(null), 4000);
  }, []);

  const removeHistoryItem = useCallback((id) => {
    setViewingHistoryId((current) => (current === id ? null : current));
    setHistory((prev) => {
      const next = prev.filter((item) => item.id !== id);
      if (next.length === 0) {
        localStorage.removeItem(HISTORY_KEY);
      } else {
        persistHistory(next);
      }
      return next;
    });
  }, []);

  const closeHistoryModal = useCallback(() => setViewingHistoryId(null), []);

  useEffect(() => {
    if (!viewingHistoryId) return;
    const onKeyDown = (e) => {
      if (e.key === "Escape") closeHistoryModal();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [viewingHistoryId, closeHistoryModal]);

  useEffect(() => {
    fetch(`${API}/health`)
      .then((r) => r.json())
      .then((data) => {
        setHealth(data);
        if (data.default_conf_cluster != null) setConfCluster(data.default_conf_cluster);
        if (data.default_conf_cell != null) setConfCell(data.default_conf_cell);
        if (data.default_iou != null) setIou(data.default_iou);
        if (data.expand_px != null) setExpandPx(data.expand_px);
      })
      .catch(() => setHealth({ pipeline_loaded: false, error: true }));
  }, []);

  const onSelectFile = (selected) => {
    if (!selected?.type.startsWith("image/")) {
      showToast("Please select an image file.", true);
      return;
    }
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
  };

  const clear = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const runInference = async () => {
    if (!file) return;
    setLoading(true);
    const form = new FormData();
    form.append("file", file);
    form.append("conf_cluster", String(confCluster));
    form.append("conf_cell", String(confCell));
    form.append("iou", String(iou));
    form.append("expand_px", String(expandPx));

    try {
      const res = await fetch(`${API}/predict`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Inference failed");
      setResult(data);
      setActiveTab("results");
      const entry = buildHistoryEntry(data, file.name);
      setHistory((prev) => {
        const next = [entry, ...prev].slice(0, HISTORY_MAX);
        persistHistory(next);
        return next;
      });
      showToast(`Overall: ${data.overall_adequacy} · ${data.clusters?.length ?? 0} clusters`);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      setLoading(false);
    }
  };

  const status = !health
    ? { text: "Checking pipeline…", kind: "loading" }
    : health.error && !health.pipeline_loaded
      ? { text: "Server offline", kind: "error" }
      : health.pipeline_loaded
        ? { text: "Pipeline Ready", kind: "ready" }
        : { text: "Setup required", kind: "warn" };

  const setupHint = health?.error;

  return (
    <div className="app">
      <div className="bg-grid" aria-hidden="true" />

      <header className="header">
        <div className="logo">
          <span className="logo-mark">ZCMC</span>
          <div>
            <h1>AI-Assisted Rose System for FNAB</h1>
            <p className="subtitle">YOLOv5m ONNX</p>
          </div>
        </div>
        <span className={`status-badge status-${status.kind}`}>{status.text}</span>
      </header>

      <main className="layout">
        <section className="panel">
          <h2>Input</h2>

          <div
            className={`dropzone${file ? " has-file" : ""}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              e.currentTarget.classList.add("dragover");
            }}
            onDragLeave={(e) => e.currentTarget.classList.remove("dragover")}
            onDrop={(e) => {
              e.preventDefault();
              e.currentTarget.classList.remove("dragover");
              if (e.dataTransfer.files[0]) onSelectFile(e.dataTransfer.files[0]);
            }}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => onSelectFile(e.target.files?.[0])}
            />
            {!preview ? (
              <div className="dropzone-inner">
                <p className="drop-title">Drop an image here</p>
                <p className="drop-hint">or click to browse</p>
              </div>
            ) : (
              <img src={preview} alt="Preview" className="preview-img" />
            )}
          </div>

          <label className="field">
            <span>
              Cluster conf <strong>{confCluster.toFixed(2)}</strong>
            </span>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              value={confCluster}
              onChange={(e) => setConfCluster(Number(e.target.value))}
            />
          </label>

          <label className="field">
            <span>
              Cell conf <strong>{confCell.toFixed(2)}</strong>
            </span>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              value={confCell}
              onChange={(e) => setConfCell(Number(e.target.value))}
            />
          </label>

          <label className="field">
            <span>
              NMS IoU <strong>{iou.toFixed(2)}</strong>
            </span>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              value={iou}
              onChange={(e) => setIou(Number(e.target.value))}
            />
          </label>

          <label className="field">
            <span>
              Expand (px) <strong>{expandPx}</strong>
            </span>
            <input
              type="range"
              min="0"
              max="50"
              step="1"
              value={expandPx}
              onChange={(e) => setExpandPx(Number(e.target.value))}
            />
          </label>

          <button className="btn primary" disabled={!file || loading} onClick={runInference}>
            {loading ? "Running pipeline…" : "Run"}
          </button>
          <button className="btn ghost" disabled={!file || loading} onClick={clear}>
            Clear
          </button>

          {health && (
            <div className="model-meta">
              <div>
                <strong>Cluster ONNX:</strong>{" "}
                {health.cluster_weights_exists ? "found" : "missing"}
              </div>
              <div>
                <strong>Cell ONNX:</strong> {health.cell_weights_exists ? "found" : "missing"}
              </div>
              <div>
                <strong>Filter mode:</strong> {health.mode ?? "center"}
              </div>
              <div>
                <strong>YOLOv5 utils:</strong> {health.yolo_utils ? "ok" : "missing — clone yolov5 repo"}
              </div>
            </div>
          )}

          {setupHint && !health?.pipeline_loaded && (
            <p className="hint setup-hint">{setupHint}</p>
          )}
        </section>

        <section className="panel results-panel">
          <div className="results-header">
            <div className="tab-bar" role="tablist" aria-label="Results views">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "results"}
                className={`tab${activeTab === "results" ? " active" : ""}`}
                onClick={() => setActiveTab("results")}
              >
                Results
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "history"}
                className={`tab${activeTab === "history" ? " active" : ""}`}
                onClick={() => setActiveTab("history")}
              >
                History
                {history.length > 0 && <span className="tab-count">{history.length}</span>}
              </button>
            </div>
            {activeTab === "results" && result && (
              <span
                className={`chip adequacy-chip ${
                  result.overall_adequacy === "ADEQUATE" ? "adequate" : "inadequate"
                }`}
              >
                {result.overall_adequacy}
              </span>
            )}
            {activeTab === "history" && history.length > 0 && (
              <button
                type="button"
                className="btn-clear-history"
                onClick={() => {
                  setHistory([]);
                  setViewingHistoryId(null);
                  localStorage.removeItem(HISTORY_KEY);
                }}
              >
                Clear
              </button>
            )}
          </div>

          {activeTab === "history" ? (
            history.length === 0 ? (
              <div className="placeholder">
                <p>No runs yet. Annotated outputs from the last 10 pipeline runs will appear here.</p>
              </div>
            ) : (
              <ul className="history-grid">
                {history.map((item) => (
                  <li key={item.id} className="history-card">
                    <div className="history-thumb-wrap">
                      <img
                        src={`data:image/jpeg;base64,${item.annotated}`}
                        alt={`Annotated: ${item.imageName}`}
                        className="history-thumb"
                        loading="lazy"
                      />
                      <button
                        type="button"
                        className="history-view"
                        aria-label={`View details for ${item.imageName}`}
                        title="View run details"
                        onClick={() => setViewingHistoryId(item.id)}
                      >
                        <ViewIcon />
                      </button>
                      <button
                        type="button"
                        className="history-delete"
                        aria-label={`Remove ${item.imageName} from history`}
                        title="Remove from history"
                        onClick={() => removeHistoryItem(item.id)}
                      >
                        ×
                      </button>
                    </div>
                    <div className="history-card-meta">
                      <span
                        className={`tag ${
                          item.overallAdequacy === "ADEQUATE" ? "tag-ok" : "tag-bad"
                        }`}
                      >
                        {item.overallAdequacy}
                      </span>
                      <span className="history-name" title={item.imageName}>
                        {item.imageName}
                      </span>
                      <span className="history-detail">
                        {item.clusterCount} cluster{item.clusterCount === 1 ? "" : "s"}
                      </span>
                      <time className="history-time" dateTime={item.createdAt}>
                        {formatHistoryTime(item.createdAt)}
                      </time>
                    </div>
                  </li>
                ))}
              </ul>
            )
          ) : !result ? (
            <div className="placeholder">
              <p>
                Pipeline output: cluster polygons, filtered cells, and ADEQUATE / INADEQUATE labels.
              </p>
            </div>
          ) : (
            <>
              <div className="stats-row">
                <div className="stat">
                  <span className="stat-val">{result.clusters?.length ?? 0}</span>
                  <span className="stat-label">Clusters</span>
                </div>
                <div className="stat">
                  <span className="stat-val">{result.total_cells_raw}</span>
                  <span className="stat-label">Cells (raw)</span>
                </div>
                <div className="stat">
                  <span className="stat-val">{result.total_cells_filtered}</span>
                  <span className="stat-label">Cells (filtered)</span>
                </div>
              </div>

              <div className="compare">
                <figure>
                  <figcaption>Original</figcaption>
                  <img src={`data:image/jpeg;base64,${result.original}`} alt="Original" />
                </figure>
                <figure>
                  <figcaption>Annotated</figcaption>
                  <img src={`data:image/jpeg;base64,${result.annotated}`} alt="Annotated" />
                </figure>
              </div>

              {result.clusters?.length > 0 && (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Cluster</th>
                        <th>Conf</th>
                        <th>Cells</th>
                        <th>Adequacy</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.clusters.map((c) => (
                        <tr key={c.cluster_id} className={c.adequacy === "ADEQUATE" ? "row-ok" : "row-bad"}>
                          <td>C{c.cluster_id}</td>
                          <td>{(c.confidence * 100).toFixed(1)}%</td>
                          <td>{c.cell_count}</td>
                          <td>
                            <span className={`tag ${c.adequacy === "ADEQUATE" ? "tag-ok" : "tag-bad"}`}>
                              {c.adequacy}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </section>
      </main>

      {toast && (
        <div className={`toast${toast.isError ? " error" : ""}`} role="status">
          {toast.message}
        </div>
      )}

      {viewingHistoryId && (() => {
        const item = history.find((h) => h.id === viewingHistoryId);
        if (!item) return null;
        return <HistoryDetailModal item={item} onClose={closeHistoryModal} />;
      })()}
    </div>
  );
}
