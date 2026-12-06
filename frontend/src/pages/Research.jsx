import { useEffect, useRef, useState } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import {
  Search,
  Upload,
  FileText,
  Globe,
  BrainCircuit,
  X,
  LoaderCircle,
  Sparkles,
  CheckCircle2,
  Circle,
  Clock3,
  Flower2,
  Heart,
  Atom,
  Landmark,
  GraduationCap,
  Scale,
  BriefcaseBusiness,
  Cpu,
  Car,
  AlertCircle,
  RotateCcw,
} from "lucide-react";

import api from "../services/api";
import Sidebar from "../components/Sidebar";
import "./Research.css";

const domains = [
  { value: "auto", label: "Auto", icon: Sparkles },
  { value: "technology", label: "Technology", icon: Cpu },
  { value: "scientific", label: "Science", icon: Atom },
  { value: "medical", label: "Health", icon: Heart },
  { value: "automotive", label: "Automotive", icon: Car },
  { value: "agriculture", label: "Agriculture", icon: Flower2 },
  { value: "government_policy", label: "Policy", icon: Landmark },
  { value: "education", label: "Education", icon: GraduationCap },
  { value: "law", label: "Law", icon: Scale },
  { value: "economics", label: "Economics", icon: BriefcaseBusiness },
];

const workflowStages = [
  { name: "Query analysis", description: "Classifying the question and selecting its agents.", icon: BrainCircuit },
  { name: "Research execution", description: "Running the selected agents and preparing the report.", icon: Globe },
];

const agentLabels = {
  research: "Research Agent",
  critic: "Evidence Critic",
  trend: "Trend Agent",
  fact_verification: "Fact Verification Agent",
  judge: "Evidence Judge",
  report: "Report Agent",
};

function allocationReason(reason) {
  return String(reason || "Allocated for this query")
    .replace(/^always-on:\s*/i, "Required: ")
    .replace(/^selected:\s*/i, "Selected: ");
}

function ResearchProgress({
  activeStage,
  uploadStatus,
  error,
  onCancel,
  onRetry,
  selectedAgents,
  allocationReasons,
}) {
  const progressLabel = error
    ? "Failed"
    : activeStage === 0
      ? "Planning"
      : "Running";

  return (
    <section className="workflow-screen">
      <div className="workflow-card">
        <div className="workflow-heading">
          <div className="workflow-orbit">
            <BrainCircuit size={34} />
            <span className="orbit-dot orbit-dot-one" />
            <span className="orbit-dot orbit-dot-two" />
          </div>
          <span className="workflow-eyebrow">RESEARCHMIND WORKSPACE</span>
          <h1>{error ? "Research Stopped" : "Building your research report"}</h1>
          <p>
            {error
              ? error
              : "Your research workflow is underway. The findings are being organized into a structured report."}
          </p>
        </div>

        <div className="workflow-progress-header">
          <span>Research workflow</span>
          <span>{progressLabel}</span>
        </div>

        <div className="workflow-progress-track">
          <div className={`workflow-progress-fill ${error ? "failed" : "indeterminate"}`} />
        </div>

        <div className="workflow-stages">
          {workflowStages.map((stage, index) => {
            const Icon = stage.icon;
            const completed = !error && index < activeStage;
            const active = !error && index === activeStage;

            return (
              <div
                className={`workflow-stage ${completed ? "completed" : ""} ${active ? "active" : ""}`}
                key={stage.name}
              >
                <div className="workflow-stage-icon">
                  {completed ? (
                    <CheckCircle2 size={20} />
                  ) : active ? (
                    <LoaderCircle size={20} className="spin" />
                  ) : error && index === activeStage ? (
                    <AlertCircle size={20} style={{ color: "var(--color-error)" }} />
                  ) : (
                    <Circle size={20} />
                  )}
                </div>
                <div className="workflow-stage-symbol">
                  <Icon size={19} />
                </div>
                <div className="workflow-stage-content">
                  <strong>{stage.name}</strong>
                  <p>{stage.description}</p>
                </div>
                <span className="workflow-stage-status">
                  {completed ? "Completed" : active ? "In progress" : error && index === activeStage ? "Stopped" : "Upcoming"}
                </span>
              </div>
            );
          })}
        </div>

        <section className="workflow-assignment" aria-live="polite">
          <h2>Agents assigned to this query</h2>
          {selectedAgents.length ? (
            <ul className="workflow-agent-list">
              {selectedAgents.map((agent) => (
                <li className="workflow-agent" key={agent}>
                  <strong>{agentLabels[agent] || agent.replace(/_/g, " ")}</strong>
                  <span>{allocationReason(allocationReasons[agent])}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p>Analyzing the question and selecting the right agents...</p>
          )}
        </section>

        <div className="workflow-footer">
          <div className="workflow-footer-icon">
            <Clock3 size={17} />
          </div>
          <div style={{ flex: 1 }}>
            <strong>{uploadStatus || (error ? "Stopped" : "Research is in progress")}</strong>
            <p>
              {error
                ? "Check the backend terminal for the exact error."
                : "Keep this page open while your report is being prepared."}
            </p>
          </div>
          {error ? (
            <button className="btn btn-primary" onClick={onRetry}>
              <RotateCcw size={16} /> Try again
            </button>
          ) : (
            <button className="btn btn-secondary" onClick={onCancel}>
              Stop
            </button>
          )}
        </div>
      </div>
    </section>
  );
}

export default function Research() {
  const navigate = useNavigate();
  const location = useLocation();
  const fileInputRef = useRef(null);
  const abortRef = useRef(null);

  const retryState = location.state || {};
  const retryQuery = retryState.retryQuery || "";
  const retryDomain = retryState.retryDomain || "auto";
  const shouldAutoStart = retryState.autoStart === true;

  const [query, setQuery] = useState(retryQuery);
  const [domain, setDomain] = useState(retryDomain);
  const [useWeb, setUseWeb] = useState(true);
  const [useDocuments, setUseDocuments] = useState(true);
  const [file, setFile] = useState(null);

  const [loading, setLoading] = useState(false);
  const [activeStage, setActiveStage] = useState(0);
  const [uploadStatus, setUploadStatus] = useState("");
  const [error, setError] = useState("");
  const [selectedAgents, setSelectedAgents] = useState([]);
  const [allocationReasons, setAllocationReasons] = useState({});

  // Auto-start from History retry. Re-runs whenever retryQuery changes.
  useEffect(() => {
    if (shouldAutoStart && retryQuery && !loading) {
      console.log("[Research] Auto-starting research for:", retryQuery);
      setLoading(true);
      setActiveStage(0);
      setError("");
      setUploadStatus("Preparing your research workflow...");

      const timer = setTimeout(() => {
        runResearch(retryQuery, retryDomain, true, true);
      }, 500);

      return () => clearTimeout(timer);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [retryQuery, shouldAutoStart]);

  async function runResearch(queryText, domainValue, web, docs) {
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      console.log("[Research] Analyzing query for:", queryText);
      setUploadStatus("Analyzing the question and assigning agents...");
      const requestData = {
        query: queryText,
        domain: domainValue === "auto" ? null : domainValue,
        use_web: web,
        use_documents: docs,
      };
      const planResponse = await api.post(
        "/analyzer/analyze",
        requestData,
        { signal: controller.signal, timeout: 90000 }
      );
      const plan = planResponse.data;
      if (
        !plan?.analysis_token ||
        !Array.isArray(plan.selected_agents) ||
        !plan.selected_agents.length
      ) {
        throw new Error("The query analyzer returned an incomplete research plan.");
      }

      setSelectedAgents(
        Array.isArray(plan.selected_agents) ? plan.selected_agents : []
      );
      setAllocationReasons(plan.allocation_reasons || {});
      setActiveStage(1);
      setUploadStatus("Running the agents selected for this question...");

      const response = await api.post(
        "/research/execute",
        {
          ...requestData,
          analysis_token: plan.analysis_token,
        },
        // 3 minutes: long-form report generation can legitimately take a while
        { signal: controller.signal, timeout: 180000 }
      );

      console.log("[Research] Response received:", response.status);

      const data = response.data;
      const runId = data.run_id || data.research_run_id || data.run?.id || data.research_run?.id;

      if (!runId) throw new Error("Server responded but no run ID was returned.");

      setUploadStatus("Research complete! Opening report...");
      if (Array.isArray(data.selected_agents)) {
        setSelectedAgents(data.selected_agents);
      }
      setTimeout(() => {
        navigate(`/report/${runId}`, {
          state: { result: data, query: queryText, domain: data.domain || domainValue },
        });
      }, 800);
    } catch (err) {
      console.error("[Research] Error:", err);

      if (err.name === "CanceledError" || err.code === "ERR_CANCELED") {
        setError("Research was stopped by you.");
      } else if (err.code === "ECONNABORTED") {
        setError("The request timed out. Your internet or the backend may be slow. Check History in a minute — the run may still finish.");
      } else if (err.message === "Network Error") {
        setError("Cannot reach the backend server. Make sure the backend is running and your internet/DNS is working.");
      } else {
        const status = err.response?.status;
        const detail = err.response?.data?.detail || err.message || "Unknown error";

        if (status === 502) {
          setError("Backend server error (502). The research process crashed. Check the backend terminal.");
        } else if (status === 429) {
          setError("Rate limit exceeded. Wait a moment and try again.");
        } else if (status === 500) {
          setError(`Server error (500): ${detail}`);
        } else {
          setError(detail);
        }
      }
      setLoading(false);
    } finally {
      abortRef.current = null;
    }
  }

  const handleStartResearch = async () => {
    const trimmedQuery = query.trim();
    if (!trimmedQuery) {
      setError("Please enter a research question.");
      return;
    }
    if (!useWeb && !useDocuments) {
      setError("Select at least one research source.");
      return;
    }

    setLoading(true);
    setActiveStage(0);
    setError("");
    setSelectedAgents([]);
    setAllocationReasons({});
    setUploadStatus("Preparing your research workflow...");

    try {
      if (file) {
        setUploadStatus("Uploading your PDF...");
        const formData = new FormData();
        formData.append("file", file);
        await api.post("/documents/upload", formData, {
          headers: { "Content-Type": "multipart/form-data" },
          timeout: 120000,
        });
      }
    } catch (err) {
      setError("PDF upload failed: " + (err.message || "unknown error"));
      setLoading(false);
      return;
    }

    runResearch(trimmedQuery, domain, useWeb, useDocuments);
  };

  const handleCancel = () => {
    if (abortRef.current) abortRef.current.abort();
    setLoading(false);
    setError("Research was stopped by you.");
  };

  const handleRetryFromError = () => {
    setError("");
    setLoading(true);
    setActiveStage(0);
    setUploadStatus("Preparing your research workflow...");
    runResearch(query.trim(), domain, useWeb, useDocuments);
  };

  const handleFileChange = (event) => {
    const selectedFile = event.target.files?.[0];
    if (!selectedFile) return;
    if (!selectedFile.name.toLowerCase().endsWith(".pdf")) {
      setError("Please upload a PDF file.");
      event.target.value = "";
      return;
    }
    if (selectedFile.size > 20 * 1024 * 1024) {
      setError("The PDF must be smaller than 20 MB.");
      event.target.value = "";
      return;
    }
    setFile(selectedFile);
    setUseDocuments(true);
    setError("");
  };

  const removeFile = () => {
    setFile(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  if (loading || error) {
    return (
      <div className="app-layout">
        <Sidebar />
        <main className="page research-page">
          <ResearchProgress
            activeStage={activeStage}
            uploadStatus={uploadStatus}
            error={error}
            selectedAgents={selectedAgents}
            allocationReasons={allocationReasons}
            onCancel={handleCancel}
            onRetry={handleRetryFromError}
          />
        </main>
      </div>
    );
  }

  return (
    <div className="app-layout">
      <Sidebar />
      <main className="page research-page">
        <div className="research-container">
          <div className="research-header">
            <h1 className="research-title">Start New Research</h1>
            <p className="research-subtitle">Ask a question and choose your domain</p>
          </div>

          <div className="search-bar">
            <input
              type="text"
              className="search-input"
              placeholder="Enter your research question..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <button className="search-btn" onClick={handleStartResearch}>
              <Search size={20} />
            </button>
          </div>

          <div className="domain-section">
            <label className="section-label">Select Domain</label>
            <div className="domain-chips">
              {domains.map((d) => {
                const Icon = d.icon;
                const isActive = domain === d.value;
                return (
                  <button
                    key={d.value}
                    type="button"
                    className={`domain-chip ${isActive ? "active" : ""}`}
                    onClick={() => setDomain(d.value)}
                  >
                    <Icon size={16} />
                    <span>{d.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="sources-section">
            <label className="section-label">Research Sources</label>
            <div className="source-toggles">
              <label className={`source-toggle ${useWeb ? "active" : ""}`}>
                <input type="checkbox" checked={useWeb} onChange={(e) => setUseWeb(e.target.checked)} />
                <Globe size={18} />
                <span>Web Research</span>
              </label>
              <label className={`source-toggle ${useDocuments ? "active" : ""}`}>
                <input type="checkbox" checked={useDocuments} onChange={(e) => setUseDocuments(e.target.checked)} />
                <FileText size={18} />
                <span>Document Research</span>
              </label>
            </div>
          </div>

          <div className="upload-section">
            <label className="section-label">
              Add a research document <span className="optional">(Optional)</span>
            </label>
            <input ref={fileInputRef} type="file" accept=".pdf,application/pdf" hidden onChange={handleFileChange} />
            {!file ? (
              <button type="button" className="upload-area" onClick={() => fileInputRef.current?.click()}>
                <Upload size={20} />
                <span>Choose a PDF document</span>
                <small>PDF format · Maximum 20 MB</small>
              </button>
            ) : (
              <div className="selected-file">
                <FileText size={20} />
                <div className="selected-file-info">
                  <strong>{file.name}</strong>
                  <small>{(file.size / (1024 * 1024)).toFixed(2)} MB</small>
                </div>
                <button type="button" onClick={removeFile} aria-label="Remove">
                  <X size={16} />
                </button>
              </div>
            )}
          </div>

          <button type="button" className="start-research-btn" onClick={handleStartResearch}>
            Start Research
          </button>
        </div>
      </main>
    </div>
  );
}