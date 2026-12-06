import { useNavigate } from "react-router-dom";
import {
  BrainCircuit,
  ArrowRight,
  Search,
  ShieldCheck,
  TrendingUp,
  FileText,
  Database,
  Globe,
  CheckCircle2,
  Zap,
  Layers,
  Target,
} from "lucide-react";

import "./Landing.css";

const features = [
  {
    icon: Search,
    title: "Multi-Agent Research",
    description:
      "Six specialized AI agents work together to gather, analyze, verify, and synthesize research from multiple sources.",
  },
  {
    icon: ShieldCheck,
    title: "Evidence Verification",
    description:
      "Every claim is checked against collected evidence. Unsupported statements are flagged, not presented as facts.",
  },
  {
    icon: TrendingUp,
    title: "Trend Identification",
    description:
      "Discovers emerging developments, recent breakthroughs, and future directions in your research domain.",
  },
  {
    icon: Database,
    title: "Research Memory",
    description:
      "Stores and reuses previous research. Semantic search finds relevant past work so you don't repeat effort.",
  },
  {
    icon: Globe,
    title: "Web & Scholar Search",
    description:
      "Pulls from Tavily web search, Google Scholar, OpenAlex, and PubMed for comprehensive source coverage.",
  },
  {
    icon: FileText,
    title: "Structured Reports",
    description:
      "Generates clear, citation-rich reports with executive summaries, findings, limitations, and source lists.",
  },
];

const workflowSteps = [
  {
    number: "01",
    title: "Query Analysis",
    description:
      "Your question is analyzed to determine intent, complexity, domain, and which agents are needed.",
  },
  {
    number: "02",
    title: "Evidence Collection",
    description:
      "Research agents search web, scholarly databases, and your uploaded documents for relevant sources.",
  },
  {
    number: "03",
    title: "Critical Evaluation",
    description:
      "Critic, verification, and judge agents assess evidence quality, verify claims, and resolve conflicts.",
  },
  {
    number: "04",
    title: "Report Generation",
    description:
      "A structured report is assembled with findings, citations, limitations, and actionable insights.",
  },
];

export default function Landing() {
  const navigate = useNavigate();

  function scrollTo(id) {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  return (
    <div className="landing-page">
      {/* Navigation */}
      <nav className="landing-nav">
        <div className="landing-logo">
          <div className="landing-logo-icon">
            <BrainCircuit size={24} />
          </div>
          <span className="landing-logo-text">ResearchMind</span>
        </div>

        <div className="landing-nav-links">
          <button onClick={() => scrollTo("features")}>Features</button>
          <button onClick={() => scrollTo("about")}>About</button>
          <button onClick={() => scrollTo("how-it-works")}>How it works</button>
        </div>

        <button className="btn-get-started" onClick={() => navigate("/login")}>
          Get Started
        </button>
      </nav>

      {/* Hero Section */}
      <section className="landing-hero">
        <div className="hero-content">
          <p className="hero-eyebrow">Intelligent research platform</p>

          <h1 className="hero-title">
            Smarter Research.<br />
            Deeper Insights.
          </h1>

          <p className="hero-subtitle">
            AI-powered research assistant that finds, verifies and organizes
            reliable information for you.
          </p>

          <div className="hero-ctas">
            <button className="btn-start-research" onClick={() => navigate("/login")}>
              Start Research <ArrowRight size={18} />
            </button>
            <button className="btn-learn-more" onClick={() => scrollTo("features")}>
              Learn More
            </button>
          </div>
        </div>

        <div className="hero-visual">
          <div className="laptop-mockup">
            <div className="laptop-screen">
              <div className="screen-content">
                <div className="screen-logo-icon">
                  <BrainCircuit size={48} />
                </div>
                <span className="screen-text">ResearchMind</span>
              </div>
            </div>
            <div className="laptop-base"></div>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section id="features" className="landing-section features-section">
        <div className="section-header">
          <p className="section-eyebrow">Capabilities</p>
          <h2 className="section-title">Everything you need for rigorous research</h2>
          <p className="section-subtitle">
            Built on a multi-agent architecture that separates concerns and improves reliability.
          </p>
        </div>

        <div className="features-grid">
          {features.map((feature, index) => {
            const Icon = feature.icon;
            return (
              <div className="feature-card" key={index}>
                <div className="feature-icon">
                  <Icon size={24} />
                </div>
                <h3 className="feature-title">{feature.title}</h3>
                <p className="feature-description">{feature.description}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* About Section */}
      <section id="about" className="landing-section about-section">
        <div className="about-grid">
          <div className="about-content">
            <p className="section-eyebrow">About ResearchMind</p>
            <h2 className="section-title">Research that's evidence-aware, not just AI-generated</h2>
            <p className="about-text">
              Traditional AI tools give you answers. ResearchMind gives you a research process.
            </p>
            <p className="about-text">
              Instead of relying on a single AI model, we use six specialized agents that gather evidence,
              critique findings, verify claims, identify trends, evaluate conflicts, and generate structured reports.
            </p>
            <p className="about-text">
              The result is research that's traceable, verifiable, and grounded in real sources — not hallucinated facts.
            </p>

            <div className="about-stats">
              <div className="stat">
                <span className="stat-number">6</span>
                <span className="stat-label">Specialized Agents</span>
              </div>
              <div className="stat">
                <span className="stat-number">5+</span>
                <span className="stat-label">Research Domains</span>
              </div>
              <div className="stat">
                <span className="stat-number">100%</span>
                <span className="stat-label">Evidence-Grounded</span>
              </div>
            </div>
          </div>

          <div className="about-visual">
            <div className="architecture-diagram">
              <div className="arch-node arch-query">
                <Target size={20} />
                <span>Query</span>
              </div>
              <div className="arch-agents">
                <div className="arch-node"><Search size={16} /><span>Research</span></div>
                <div className="arch-node"><ShieldCheck size={16} /><span>Verify</span></div>
                <div className="arch-node"><TrendingUp size={16} /><span>Trends</span></div>
                <div className="arch-node"><Layers size={16} /><span>Critic</span></div>
                <div className="arch-node"><Zap size={16} /><span>Judge</span></div>
                <div className="arch-node"><FileText size={16} /><span>Report</span></div>
              </div>
              <div className="arch-node arch-output">
                <CheckCircle2 size={20} />
                <span>Report</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* How It Works Section */}
      <section id="how-it-works" className="landing-section workflow-section">
        <div className="section-header">
          <p className="section-eyebrow">Workflow</p>
          <h2 className="section-title">How ResearchMind works</h2>
          <p className="section-subtitle">
            From question to report in four structured stages.
          </p>
        </div>

        <div className="workflow-grid">
          {workflowSteps.map((step, index) => (
            <div className="workflow-card" key={index}>
              <div className="workflow-number">{step.number}</div>
              <h3 className="workflow-title">{step.title}</h3>
              <p className="workflow-description">{step.description}</p>
            </div>
          ))}
        </div>

        <div className="workflow-cta">
          <button className="btn-start-research" onClick={() => navigate("/login")}>
            Try it now <ArrowRight size={18} />
          </button>
        </div>
      </section>

      {/* Footer */}
      <footer className="landing-footer">
        <div className="footer-content">
          <div className="footer-brand">
            <div className="landing-logo-icon">
              <BrainCircuit size={20} />
            </div>
            <span className="landing-logo-text">ResearchMind</span>
          </div>
          <p className="footer-tagline">Explore. Analyze. Discover.</p>
          <p className="footer-copy">© 2026 ResearchMind AI. All rights reserved.</p>
        </div>
      </footer>
    </div>
  );
}