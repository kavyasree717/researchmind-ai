import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Search,
  FileText,
  CheckCircle2,
  Clock,
  AlertCircle,
  ArrowRight,
  RotateCcw,
  Trash2,
} from "lucide-react";

import api from "../services/api";
import Sidebar from "../components/Sidebar";
import "./History.css";

function getThumbnail(domain) {
  const map = {
    agriculture: "https://images.unsplash.com/photo-1625246333195-78d9c38ad449?w=200&q=80",
    scientific: "https://images.unsplash.com/photo-1532094349884-543bc11b234d?w=200&q=80",
    medical: "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=200&q=80",
    law: "https://images.unsplash.com/photo-1589829085413-56de8ae18c73?w=200&q=80",
    education: "https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=200&q=80",
    government_policy: "https://images.unsplash.com/photo-1541872703-74c5963631df?w=200&q=80",
  };
  return map[domain] || "https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?w=200&q=80";
}

function getStatusBadge(status) {
  if (status === "completed" || status === "active") return { label: "Completed", className: "badge-success", icon: CheckCircle2 };
  if (status === "failed") return { label: "Failed", className: "badge-error", icon: AlertCircle };
  return { label: "In Progress", className: "badge-warning", icon: Clock };
}

export default function History() {
  const navigate = useNavigate();
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState("");

  useEffect(() => {
    let cancelled = false;

    async function loadHistory() {
      try {
        const response = await api.get("/research/history?limit=100&offset=0");
        if (!cancelled) {
          const items = Array.isArray(response.data?.history) ? response.data.history : [];
          setHistory(items);
        }
      } catch (err) {
        console.error("Failed to load history", err);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadHistory();
    return () => { cancelled = true; };
  }, []);

  const filteredHistory = history.filter((item) => {
    const query = item.query || "";
    return query.toLowerCase().includes(searchTerm.toLowerCase());
  });

  function handleRetry(item) {
    if (!window.confirm(`Retry research for: "${item.query}"?`)) return;
    
    navigate("/research", {
      state: {
        retryQuery: item.query || "",
        retryDomain: item.domain || "auto",
        autoStart: true,
      },
    });
  }

  // NEW: Fetch full report data before navigating
  async function handleViewReport(item) {
    try {
      const res = await api.get(`/research/history/${item.run_id}`);
      navigate(`/report/${item.run_id}`, { state: { result: res.data } });
    } catch (err) {
      console.error("Failed to load report details", err);
      // Fallback: navigate anyway and let Report.jsx try to fetch
      navigate(`/report/${item.run_id}`);
    }
  }

  async function handleDelete(runId) {
    if (!window.confirm("Are you sure you want to delete this research run?")) return;
    
    try {
      await api.delete(`/research/history/${runId}`);
      setHistory((prev) => prev.filter((item) => item.run_id !== runId));
    } catch (err) {
      console.error("Failed to delete", err);
      alert("Failed to delete research run.");
    }
  }

  return (
    <div className="app-layout">
      <Sidebar />

      <main className="page history-page">
        <header className="page-header history-header">
          <div>
            <h1 className="page-title">Research History</h1>
            <p className="page-subtitle">Your previous research sessions</p>
          </div>
          <div className="history-search-wrap">
            <Search size={16} className="history-search-icon" />
            <input
              type="text"
              className="history-search-input"
              placeholder="Search history..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
            />
          </div>
        </header>

        <div className="history-list-container">
          {loading ? (
            <div className="history-loading">Loading history...</div>
          ) : filteredHistory.length === 0 ? (
            <div className="history-empty">
              <FileText size={32} />
              <p>{searchTerm ? "No matches found." : "No research history yet."}</p>
            </div>
          ) : (
            <div className="history-list">
              {filteredHistory.map((item) => {
                const status = getStatusBadge(item.status);
                const StatusIcon = status.icon;
                const date = item.started_at
                  ? new Date(item.started_at).toLocaleDateString(undefined, {
                      year: "numeric",
                      month: "short",
                      day: "numeric",
                    })
                  : "";

                return (
                  <div key={item.run_id} className="history-item">
                    <img
                      src={getThumbnail(item.domain)}
                      alt=""
                      className="history-thumb"
                      onError={(e) => { e.target.style.display = 'none'; }}
                    />

                    <div className="history-details">
                      <h3 className="history-title">{item.query || "Untitled Research"}</h3>
                      <div className="history-meta">
                        <span className="badge badge-muted">{item.domain || "General"}</span>
                        <span className="text-muted text-sm">{date}</span>
                      </div>
                    </div>

                    <div className={`badge ${status.className} history-status`}>
                      <StatusIcon size={12} />
                      {status.label}
                    </div>

                    <div className="history-actions">
                      <button
                        className="btn-icon retry-btn"
                        onClick={() => handleRetry(item)}
                        title="Retry this research"
                      >
                        <RotateCcw size={16} />
                      </button>
                      <button
                        className="btn-icon view-btn"
                        onClick={() => handleViewReport(item)}
                        title="View Report"
                      >
                        <ArrowRight size={16} />
                      </button>
                      <button
                        className="btn-icon delete-btn"
                        onClick={() => handleDelete(item.run_id)}
                        title="Delete"
                      >
                        <Trash2 size={16} />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}