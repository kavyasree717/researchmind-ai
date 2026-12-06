import { useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  BrainCircuit,
  Mail,
  Lock,
  Eye,
  EyeOff,
  User,
} from "lucide-react";

import api from "../services/api";
import "./auth.css";

export default function Auth() {
  const navigate = useNavigate();
  const [mode, setMode] = useState("login");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [form, setForm] = useState({
    email: "",
    password: "",
    full_name: "",
    confirm_password: "",
  });

  function update(field, value) {
    setForm((prev) => ({ ...prev, [field]: value }));
    setError("");
  }

  function switchMode(next) {
    setMode(next);
    setError("");
    setForm({
      email: "",
      password: "",
      full_name: "",
      confirm_password: "",
    });
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");

    try {
      if (mode === "login") {
        const response = await api.post("/auth/login", {
          email: form.email,
          password: form.password,
        });

        const token = response.data?.access_token;

        if (!token) {
          throw new Error("No access token returned.");
        }

        localStorage.setItem("access_token", token);
        // Redirect to dashboard after successful login
        navigate("/dashboard", { replace: true });
      } else {
        if (form.password !== form.confirm_password) {
          throw new Error("Passwords do not match.");
        }

        if (form.password.length < 6) {
          throw new Error("Password must be at least 6 characters.");
        }

        await api.post("/auth/register", {
          email: form.email,
          password: form.password,
          full_name: form.full_name,
        });

        setError("Account created. Please sign in.");
        setMode("login");
      }
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          err.message ||
          "Something went wrong."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-page">
      <div className="auth-brand">
        <div className="auth-brand-inner">
          <div className="auth-brand-logo">
            <BrainCircuit size={56} />
          </div>
          <h1 className="auth-brand-title">ResearchMind</h1>
          <p className="auth-brand-tagline">
            Explore. Analyze. Discover.
          </p>
        </div>
      </div>

      <div className="auth-form-panel">
        <div className="auth-form-card">
          <div className="auth-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "login"}
              className={`auth-tab ${mode === "login" ? "active" : ""}`}
              onClick={() => switchMode("login")}
            >
              Login
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "register"}
              className={`auth-tab ${mode === "register" ? "active" : ""}`}
              onClick={() => switchMode("register")}
            >
              Register
            </button>
          </div>

          {mode === "login" ? (
            <>
              <h2 className="auth-heading">Welcome Back!</h2>
              <p className="auth-subheading">
                Sign in to continue your research journey
              </p>
            </>
          ) : (
            <>
              <h2 className="auth-heading">Create Account</h2>
              <p className="auth-subheading">
                Start your research journey with ResearchMind
              </p>
            </>
          )}

          <form className="auth-form" onSubmit={handleSubmit} noValidate>
            {mode === "register" && (
              <div className="auth-field">
                <label className="auth-label" htmlFor="full_name">
                  Full name
                </label>
                <div className="auth-input-wrap">
                  <User size={16} className="auth-input-icon" />
                  <input
                    id="full_name"
                    type="text"
                    className="auth-input"
                    placeholder="John Doe"
                    value={form.full_name}
                    onChange={(event) =>
                      update("full_name", event.target.value)
                    }
                    required
                  />
                </div>
              </div>
            )}

            <div className="auth-field">
              <label className="auth-label" htmlFor="email">
                Email address
              </label>
              <div className="auth-input-wrap">
                <Mail size={16} className="auth-input-icon" />
                <input
                  id="email"
                  type="email"
                  className="auth-input"
                  placeholder="you@example.com"
                  value={form.email}
                  onChange={(event) => update("email", event.target.value)}
                  required
                />
              </div>
            </div>

            <div className="auth-field">
              <label className="auth-label" htmlFor="password">
                Password
              </label>
              <div className="auth-input-wrap">
                <Lock size={16} className="auth-input-icon" />
                <input
                  id="password"
                  type={showPassword ? "text" : "password"}
                  className="auth-input"
                  placeholder="••••••••"
                  value={form.password}
                  onChange={(event) =>
                    update("password", event.target.value)
                  }
                  required
                />
                <button
                  type="button"
                  className="auth-eye"
                  onClick={() => setShowPassword((v) => !v)}
                  aria-label="Toggle password visibility"
                >
                  {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
            </div>

            {mode === "register" && (
              <div className="auth-field">
                <label className="auth-label" htmlFor="confirm_password">
                  Confirm password
                </label>
                <div className="auth-input-wrap">
                  <Lock size={16} className="auth-input-icon" />
                  <input
                    id="confirm_password"
                    type={showConfirm ? "text" : "password"}
                    className="auth-input"
                    placeholder="••••••••"
                    value={form.confirm_password}
                    onChange={(event) =>
                      update("confirm_password", event.target.value)
                    }
                    required
                  />
                  <button
                    type="button"
                    className="auth-eye"
                    onClick={() => setShowConfirm((v) => !v)}
                    aria-label="Toggle password visibility"
                  >
                    {showConfirm ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>
            )}

            <div className="auth-switch-row">
              {mode === "login" ? (
                <span className="auth-switch">
                  Don't have an account?{" "}
                  <button type="button" onClick={() => switchMode("register")}>
                    Sign up
                  </button>
                </span>
              ) : (
                <span className="auth-switch">
                  Already have an account?{" "}
                  <button type="button" onClick={() => switchMode("login")}>
                    Sign in
                  </button>
                </span>
              )}
            </div>

            {error && (
              <div
                className={`auth-message ${
                  error.includes("created") ? "success" : "error"
                }`}
                role="alert"
              >
                {error}
              </div>
            )}

            <button
              type="submit"
              className="auth-submit"
              disabled={loading}
            >
              {loading
                ? "Please wait..."
                : mode === "login"
                  ? "Sign In"
                  : "Create Account"}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}