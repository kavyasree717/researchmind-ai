import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  FileText,
  CheckCircle2,
  PlayCircle,
  BarChart3,
  ChevronRight,
  TrendingUp,
} from "lucide-react";

import api from "../services/api";
import Sidebar from "../components/Sidebar";
import "./Dashboard.css";

const statCards = [
  { id: "total", label: "Total Research", icon: FileText, color: "forest" },
  { id: "completed", label: "Completed", icon: CheckCircle2, color: "success" },
  { id: "in_progress", label: "In Progress", icon: PlayCircle, color: "accent" },
  { id: "saved", label: "Saved Reports", icon: BarChart3, color: "info" },
];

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

export default function Dashboard() {
  const navigate = useNavigate();
  const [user, setUser] = useState(null);
  const [recentHistory, setRecentHistory] = useState([]);
  const [stats, setStats] = useState({ total: 0, completed: 0, in_progress: 0, saved: 0 });

  useEffect(() => {
    let cancelled = false;

    async function loadData() {
      try {
        const userRes = await api.get("/auth/me");
        if (!cancelled) setUser(userRes.data || {});

        const historyRes = await api.get("/research/history?limit=100&offset=0");
        const allItems = Array.isArray(historyRes.data?.history) ? historyRes.data.history : [];

        if (!cancelled) {
          setRecentHistory(allItems.slice(0, 5));

          const total = allItems.length;
          const completed = allItems.filter((i) => i.status === "completed" || i.status === "active").length;
          const inProgress = allItems.filter((i) => i.status === "running" || i.status === "pending").length;
          const saved = allItems.filter((i) => i.has_report || i.status === "completed" || i.status === "active").length;

          setStats({ total, completed, in_progress: inProgress, saved });
        }
      } catch (err) {
        console.error("Dashboard load failed", err);
      }
    }

    loadData();
    return () => { cancelled = true; };
  }, []);

  const firstName = (user?.full_name || user?.name || "Researcher").split(" ")[0];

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

  return (
    <div className="app-layout">
      <Sidebar />

      <main className="page dashboard-page">
        <header className="page-header dashboard-header">
          <div>
            <h1 className="dashboard-welcome">Welcome back, {firstName}!</h1>
            <p className="page-subtitle">Here's your research overview.</p>
          </div>
        </header>

        <section className="stats-grid">
          {statCards.map((stat) => {
            const Icon = stat.icon;
            return (
              <div className="stat-card" key={stat.id}>
                <div className={`stat-icon stat-icon-${stat.color}`}>
                  <Icon size={20} />
                </div>
                <div className="stat-info">
                  <span className="stat-label">{stat.label}</span>
                  <span className="stat-value">{stats[stat.id] || 0}</span>
                </div>
              </div>
            );
          })}
        </section>

        <section className="dashboard-content">
          <div className="recent-research">
            <div className="section-header">
              <h2 className="section-title">Recent Research</h2>
              <button className="link-btn" onClick={() => navigate("/history")}>
                View all <ChevronRight size={14} />
              </button>
            </div>

            <div className="research-list">
              {recentHistory.length === 0 ? (
                <div className="empty-state">
                  <FileText size={32} className="text-muted" />
                  <p>No research yet. Start your first project!</p>
                </div>
              ) : (
                recentHistory.map((item) => (
                  <div
                    key={item.run_id}
                    className="research-item"
                    onClick={() => handleViewReport(item)}
                  >
                    <img
                      src={getThumbnail(item.domain)}
                      alt=""
                      className="research-thumb"
                      onError={(e) => { e.target.style.display = 'none'; }}
                    />
                    <div className="research-details">
                      <h3 className="research-title">{item.query || "Untitled Research"}</h3>
                      <div className="research-meta">
                        <span className="badge badge-muted">{item.domain || "General"}</span>
                        <span className="text-muted text-sm">
                          {item.status} • {item.started_at ? new Date(item.started_at).toLocaleDateString() : "Recently"}
                        </span>
                      </div>
                    </div>
                    <ChevronRight size={18} className="text-subtle" />
                  </div>
                ))
              )}
            </div>
          </div>

          <aside className="quote-card">
            <div className="quote-content">
              <h3>Research is the key to a better tomorrow.</h3>
              <div className="quote-icon">
                <TrendingUp size={24} />
              </div>
            </div>
          </aside>
        </section>
      </main>
    </div>
  );
}