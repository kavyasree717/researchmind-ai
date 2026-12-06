import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  User,
  Mail,
  Bell,
  LogOut,
  Shield,
  Info,
} from "lucide-react";

import api from "../services/api";
import Sidebar from "../components/Sidebar";
import "./Settings.css";

export default function Settings() {
  const navigate = useNavigate();
  const [user, setUser] = useState(null);
  const [notifications, setNotifications] = useState(true);

  useEffect(() => {
    let cancelled = false;
    async function loadUser() {
      try {
        const response = await api.get("/auth/me");
        if (!cancelled) setUser(response.data);
      } catch (err) {
        console.error("Failed to load user", err);
      }
    }
    loadUser();
    return () => { cancelled = true; };
  }, []);

  function handleLogout() {
    localStorage.removeItem("access_token");
    navigate("/login");
  }

  const name = user?.full_name || user?.name || "Researcher";
  const email = user?.email || "user@example.com";

  return (
    <div className="app-layout">
      <Sidebar />

      <main className="page settings-page">
        <header className="page-header">
          <div>
            <h1 className="page-title">Settings</h1>
            <p className="page-subtitle">Manage your account and preferences</p>
          </div>
        </header>

        <div className="settings-grid">
          {/* Profile Card */}
          <div className="card settings-card">
            <div className="card-header">
              <div className="settings-icon-wrap">
                <User size={20} />
              </div>
              <div>
                <h2 className="card-title">Profile Information</h2>
                <p className="card-description">Your account details</p>
              </div>
            </div>
            <div className="settings-content">
              <div className="setting-row">
                <label className="setting-label">Full Name</label>
                <div className="setting-value">{name}</div>
              </div>
              <div className="setting-row">
                <label className="setting-label">Email Address</label>
                <div className="setting-value">{email}</div>
              </div>
            </div>
          </div>

          {/* Preferences Card */}
          <div className="card settings-card">
            <div className="card-header">
              <div className="settings-icon-wrap">
                <Bell size={20} />
              </div>
              <div>
                <h2 className="card-title">Preferences</h2>
                <p className="card-description">Customize your experience</p>
              </div>
            </div>
            <div className="settings-content">
              <div className="setting-row">
                <div className="setting-info">
                  <label className="setting-label">Email Notifications</label>
                  <p className="setting-desc">Receive weekly research digests</p>
                </div>
                <label className="toggle-switch">
                  <input
                    type="checkbox"
                    checked={notifications}
                    onChange={(e) => setNotifications(e.target.checked)}
                  />
                  <span className="toggle-slider"></span>
                </label>
              </div>
            </div>
          </div>

          {/* Security / Session Card */}
          <div className="card settings-card">
            <div className="card-header">
              <div className="settings-icon-wrap">
                <Shield size={20} />
              </div>
              <div>
                <h2 className="card-title">Session</h2>
                <p className="card-description">Manage your login status</p>
              </div>
            </div>
            <div className="settings-content">
              <div className="setting-row">
                <div className="setting-info">
                  <label className="setting-label">Sign Out</label>
                  <p className="setting-desc">End your current session on this device</p>
                </div>
                <button className="btn btn-secondary btn-danger-outline" onClick={handleLogout}>
                  <LogOut size={16} /> Sign Out
                </button>
              </div>
            </div>
          </div>

          {/* About Card */}
          <div className="card settings-card">
            <div className="card-header">
              <div className="settings-icon-wrap">
                <Info size={20} />
              </div>
              <div>
                <h2 className="card-title">About</h2>
                <p className="card-description">Application information</p>
              </div>
            </div>
            <div className="settings-content">
              <div className="setting-row">
                <label className="setting-label">Version</label>
                <div className="setting-value">1.0.0 (Beta)</div>
              </div>
              <div className="setting-row">
                <label className="setting-label">Build</label>
                <div className="setting-value">2026.11.22</div>
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}