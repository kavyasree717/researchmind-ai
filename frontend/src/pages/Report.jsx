import { useEffect, useState } from "react";
import { useParams, useNavigate, useLocation } from "react-router-dom";
import { Download, Printer, ArrowLeft } from "lucide-react";

import api from "../services/api";
import Sidebar from "../components/Sidebar";
import "./Report.css";

const parseData = (value) => {
  if (typeof value !== "string") return value;

  try {
    return JSON.parse(value);
  } catch {
    return value;
  }
};

const getText = (value) => {
  if (typeof value === "string") return value;
  if (typeof value === "number") return String(value);

  if (value && typeof value === "object") {
    return (
      value.content ||
      value.body ||
      value.text ||
      value.claim ||
      value.description ||
      ""
    );
  }

  return "";
};

const getArray = (value) => (Array.isArray(value) ? value : []);

const normalizeReport = (payload) => {
  let data = parseData(payload);

  if (!data || typeof data !== "object" || Array.isArray(data)) {
    return null;
  }

  if (Array.isArray(data.reports) && data.reports.length > 0) {
    data = parseData(data.reports[0]?.content);
  } else if (data.report) {
    data = parseData(data.report);
  }

  if (!data || typeof data !== "object" || Array.isArray(data)) {
    return null;
  }

  return data;
};

const normalizeCitationId = (value) => {
  const id = String(value || "")
    .trim()
    .replace(/^\[|\]$/g, "")
    .toUpperCase();
  return /^(E|M)\d+$/.test(id) ? id : "";
};

const getCitationIdsFromText = (text) =>
  [...String(text || "").matchAll(/\[(?:E|M)\d+\]/gi)]
    .map((match) => normalizeCitationId(match[0]))
    .filter(Boolean);

const repairCitationArtifacts = (value) =>
  String(value || "")
    .replace(/\[\s*(\[(?:E|M)\d+\])\s*\]/gi, "$1")
    .replace(
      /([.!?])[ \t]+((?:\[(?:E|M)\d+\][ \t]*)+)/gi,
      " $2$1"
    )
    .replace(/\s{2,}/g, " ")
    .trim();

const getCitations = (claim) => {
  if (!claim || typeof claim !== "object") return [];

  return getArray(claim.citations)
    .map((citation) => {
      if (typeof citation === "string") return citation;
      if (citation && typeof citation === "object") {
        return citation.evidence_id || citation.id || "";
      }
      return "";
    })
    .map(normalizeCitationId)
    .filter(Boolean);
};

const getClaimText = (claim) => {
  const text = repairCitationArtifacts(getText(claim));
  if (!text) return "";

  const trailingCitations = text.match(
    /(\s*(?:\[(?:E|M)\d+\]\s*)+)([.!?]*)$/i
  );
  const sourceCitationIds = getCitations(claim);

  if (!trailingCitations) {
    const inlineIds = new Set(getCitationIdsFromText(text));
    const missingIds = sourceCitationIds.filter((id) => !inlineIds.has(id));
    if (missingIds.length === 0) return text;

    const punctuation = text.match(/[.!?]+$/)?.[0] || "";
    let body = punctuation
      ? text.slice(0, -punctuation.length).trim()
      : text;
    body = body
      .replace(
        /(?:,?\s*)?(?:as\s+)?(?:supported|substantiated|stated|reported|described|shown|indicated|found|suggested)\s+by\s*$/i,
        ""
      )
      .replace(/(?:,?\s*)?according\s+to\s*$/i, "")
      .trim();

    if (!body) return "";
    return `${body} ${missingIds.map((id) => `[${id}]`).join(" ")}${punctuation}`;
  }

  const trailingIds = trailingCitations
    ? getCitationIdsFromText(trailingCitations[1])
    : [];
  let body = text.slice(0, trailingCitations.index).trim();

  const citations = [...new Set([
    ...trailingIds,
    ...sourceCitationIds,
  ])];
  if (citations.length === 0) return text;

  body = body
    .replace(
      /(?:,?\s*)?(?:as\s+)?(?:supported|substantiated|stated|reported|described|shown|indicated|found|suggested)\s+by\s*[.!?]*$/i,
      ""
    )
    .replace(/(?:,?\s*)?according\s+to\s*[.!?]*$/i, "")
    .replace(/[ \t]*[.!?]+$/, "")
    .trim();

  if (!body) return "";

  const inlineIds = new Set(getCitationIdsFromText(body));
  const citationsToAppend = citations.filter((id) => !inlineIds.has(id));
  const citationText = citationsToAppend.map((id) => `[${id}]`).join(" ");
  const punctuation = trailingCitations?.[2] || "";

  if (!citationText) {
    return `${body}${punctuation}`;
  }

  return `${body} ${citationText}${punctuation}`;
};

const getMarkdownSections = (markdown) => {
  const sections = {};
  const headings = [
    ...String(markdown || "").matchAll(
      /^##\s+(?:\d+\.\s*)?(Clear Explanation|Key Insights|Conclusion|References)\s*$/gim
    ),
  ];

  headings.forEach((match, index) => {
    const start = match.index + match[0].length;
    const end = headings[index + 1]?.index ?? String(markdown).length;
    const key = match[1].toLowerCase().replace(/\s+/g, "-");
    sections[key] = String(markdown).slice(start, end).trim();
  });

  return sections;
};

const parseMarkdownReferences = (text) =>
  String(text || "")
    .split(/\r?\n/)
    .map((line) => {
      const match = line.match(
        /^\s*(?:[-*]|\d+\.)\s*(?:\[(E|M)\d+\]\s*)?\[([^\]]+)\]\((https?:\/\/\S+?)\)(?:\s+[-—]\s+(.+))?\s*$/i
      );
      if (!match) return null;

      const idMatch = line.match(/\[((?:E|M)\d+)\]/i);
      return {
        id: normalizeCitationId(idMatch?.[1]),
        title: match[2],
        url: match[3],
        publication_details: match[4] || "",
      };
    })
    .filter(Boolean);

const normalizeReference = (reference) => ({
  ...(reference && typeof reference === "object" ? reference : {}),
  id: normalizeCitationId(
    reference?.id || reference?.evidence_id || reference?.reference_id
  ),
  title: getText(reference?.title) || "Untitled source",
  url: getText(reference?.url || reference?.link),
});

const uniqueParagraphs = (values) => {
  const seen = new Set();
  return values
    .flatMap((value) => String(value || "").split(/\n\s*\n/))
    .map(repairCitationArtifacts)
    .filter((value) => {
      const key = value.toLowerCase();
      if (!value || seen.has(key)) return false;
      seen.add(key);
      return true;
    });
};

const getReportContent = (report, fallbackQuestion) => {
  const metadata = report.metadata || {};
  const markdown = getText(report.report_markdown);
  const markdownSections = getMarkdownSections(markdown);
  const sections = getArray(report.sections);
  const isKeyInsightSection = (section) => {
    const id = String(section?.id || "").toLowerCase();
    const title = String(section?.title || section?.heading || "").toLowerCase();
    return (
      id.includes("key") ||
      title === "key insights" ||
      title === "key findings" ||
      title === "key points"
    );
  };

  const explanationSections = sections.filter((section) => {
    const id = String(section?.id || "").toLowerCase();
    const title = String(section?.title || section?.heading || "").toLowerCase();
    return (
      id.includes("clear-explanation") ||
      title === "clear explanation"
    );
  });

  let explanationValues = explanationSections.flatMap((section) => {
    const claims = getArray(section.claims).map(getClaimText);
    const body = getText(section.content || section.body);
    return [...claims, ...(body ? [body] : [])];
  });

  if (explanationValues.length === 0) {
    const legacyDetails = getArray(report.details);
    explanationValues = legacyDetails
      .filter((detail) => {
        const heading = String(detail?.heading || "").toLowerCase();
        return heading !== "key insights" && heading !== "key findings";
      })
      .map((detail) => getText(detail?.body || detail))
      .filter(Boolean);
  }

  if (explanationValues.length === 0) {
    explanationValues = sections
      .filter((section) => !isKeyInsightSection(section))
      .flatMap((section) => {
        const claims = getArray(section.claims).map(getClaimText);
        const body = getText(section.content || section.body);
        return [...claims, ...(body ? [body] : [])];
      });
  }

  if (explanationValues.length === 0) {
    explanationValues = [
      getText(report.answer) ||
        getText(report.executive_summary) ||
        markdownSections["clear-explanation"] ||
        "The available evidence did not establish a reliable direct answer.",
    ];
  }

  const explanation = uniqueParagraphs(explanationValues);

  let insightValues = sections
    .filter(isKeyInsightSection)
    .flatMap((section) => {
      const claims = getArray(section.claims).map(getClaimText);
      const body = getText(section.content || section.body);
      return [...claims, ...(body ? [body] : [])];
    });

  if (insightValues.length === 0) {
    insightValues = getArray(report.key_points).map(getClaimText);
  }
  if (insightValues.length === 0 && markdownSections["key-insights"]) {
    insightValues = markdownSections["key-insights"]
      .split(/\r?\n/)
      .map((line) => line.replace(/^\s*(?:[•\-*]|\d+\.)\s*/, "").trim())
      .filter(Boolean);
  }

  const evidenceNotes = uniqueParagraphs([
    ...getArray(report.uncertainties),
    ...getArray(report.limitations),
    ...getArray(report.conflicts),
  ].map(getText)).filter(
    (note) =>
      !/\b(verifier|judge|agent|validation|boundary|weak_only|excluded_unverified|source-context|internal diagnostic|15–20 insight target)\b/i.test(
        note
      )
  );

  const answer = getText(report.answer);
  let conclusion =
    getClaimText(report.conclusion) ||
    markdownSections.conclusion ||
    answer ||
    "The available evidence does not support a definitive conclusion.";

  const normalizeForComparison = (text) =>
    String(text || "")
      .replace(/\[(?:E|M)\d+\]/gi, "")
      .replace(/[^a-z0-9]+/gi, " ")
      .trim()
      .toLowerCase();
  const normalizedConclusion = normalizeForComparison(conclusion);
  const repeatsExplanation = explanation.some(
    (paragraph) =>
      normalizeForComparison(paragraph) === normalizedConclusion
  );

  if (repeatsExplanation) {
    conclusion =
      evidenceNotes.slice(0, 2).join(" ") ||
      "The available evidence supports the cited findings above within the documented scope.";
  }

  const citationTexts = [...explanation, ...insightValues, conclusion];
  const citedIds = new Set(
    citationTexts.flatMap(getCitationIdsFromText)
  );

  const sourceValues = getArray(
    report.references?.length ? report.references : report.sources
  );
  const references = (sourceValues.length
    ? sourceValues
    : parseMarkdownReferences(markdownSections.references)
  )
    .map(normalizeReference)
    .filter((reference) => reference.id && citedIds.has(reference.id));

  const generatedAt = metadata.generated_at || report.generated_at;
  const parsedDate = generatedAt ? new Date(generatedAt) : null;
  const displayDate =
    parsedDate && !Number.isNaN(parsedDate.getTime())
      ? parsedDate.toLocaleDateString("en-US", {
          month: "long",
          day: "numeric",
          year: "numeric",
          timeZone: "UTC",
        })
      : "Date unavailable";

  return {
    title:
      getText(metadata.title) ||
      getText(report.title) ||
      getText(report.query) ||
      "Research Report",
    domain:
      getText(metadata.domain) ||
      getText(report.domain) ||
      "General research",
    date: displayDate,
    question:
      getText(report.research_question) ||
      getText(report.query) ||
      fallbackQuestion ||
      "",
    explanation,
    insights: uniqueParagraphs(insightValues).slice(0, 20),
    conclusion,
    references,
  };
};

const safeHttpUrl = (value) => {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) ? url.href : "";
  } catch {
    return "";
  }
};

const createReportMarkdown = (content) => {
  const lines = [
    `# ${content.title}`,
    "",
    `**Domain:** ${content.domain} · **Research date:** ${content.date}`,
  ];

  if (content.question) {
    lines.push(`**Research question:** ${content.question}`);
  }

  lines.push("", "## 1. Clear Explanation", "");
  lines.push(...content.explanation, "");
  lines.push("## 2. Key Insights", "");
  if (content.insights.length) {
    lines.push(
      ...content.insights.map((insight, index) => `${index + 1}. ${insight}`),
      ""
    );
  } else {
    lines.push("No distinct, citation-supported insights were established.", "");
  }
  lines.push("## 3. Conclusion", "", content.conclusion, "", "## 4. References", "");

  if (content.references.length) {
    content.references.forEach((reference) => {
      const url = safeHttpUrl(reference.url);
      const linkedTitle = url
        ? `[${reference.title}](${url})`
        : reference.title;
      const authors = Array.isArray(reference.authors)
        ? reference.authors.join(", ")
        : getText(reference.authors);
      const details = [
        authors,
        getText(reference.venue),
        getText(reference.published_date),
        getText(reference.publication_details),
      ].filter(Boolean);
      const citation = reference.id ? `[${reference.id}] ` : "";
      const publication = details.length ? ` - ${details.join("; ")}` : "";
      lines.push(`- ${citation}${linkedTitle}${publication}`);
    });
  } else {
    lines.push("No sources were cited in the report.");
  }

  return lines.join("\n").trim();
};

const renderCitedText = (text, references) => {
  const referenceIds = new Set(references.map((reference) => reference.id));
  return String(text || "")
    .split(/(\[(?:E|M)\d+\])/gi)
    .map((part, index) => {
      const id = normalizeCitationId(part.slice(1, -1));
      if (!id) return part;

      return referenceIds.has(id) ? (
        <a
          key={`${id}-${index}`}
          className="citation-link"
          href={`#reference-${id}`}
          aria-label={`Jump to reference ${id}`}
        >
          {part}
        </a>
      ) : (
        <span key={`${id}-${index}`} className="citation-tag">
          {part}
        </span>
      );
    });
};

export default function Report() {
  const { runId } = useParams();
  const navigate = useNavigate();
  const location = useLocation();

  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;

    async function loadReport() {
      setLoading(true);
      setError("");

      try {
        const stateData = location.state?.result;
        if (stateData) {
          const normalized = normalizeReport(stateData);
          if (normalized) {
            if (!cancelled) {
              setReport(normalized);
              setLoading(false);
            }
            return;
          }
        }

        const response = await api.get(`/research/history/${runId}`);
        const normalized = normalizeReport(response.data);
        if (!normalized) {
          throw new Error("The API returned an invalid report structure.");
        }

        if (!cancelled) {
          setReport(normalized);
          setLoading(false);
        }
      } catch (loadError) {
        console.error("Report loading failed:", loadError);
        if (!cancelled) {
          setError("Could not load the research report. Please try again.");
          setLoading(false);
        }
      }
    }

    loadReport();
    return () => {
      cancelled = true;
    };
  }, [runId, location.state]);

  const handleDownload = () => {
    if (!report) return;

    const content = getReportContent(report, location.state?.query);
    const blob = new Blob([createReportMarkdown(content)], {
      type: "text/markdown;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const filename = content.title
      .replace(/[^a-z0-9-_]/gi, "-")
      .slice(0, 80);

    link.href = url;
    link.download = `${filename || "research-report"}.md`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  if (loading) {
    return (
      <div className="app-layout">
        <Sidebar />
        <main className="page report-page">
          <div className="loading-spinner">Loading research report...</div>
        </main>
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="app-layout">
        <Sidebar />
        <main className="page report-page">
          <div className="error-state">
            <p>{error || "No report data is available."}</p>
            <button
              className="btn btn-primary"
              onClick={() => navigate("/history")}
            >
              Go to History
            </button>
          </div>
        </main>
      </div>
    );
  }

  const content = getReportContent(report, location.state?.query);

  return (
    <div className="app-layout">
      <Sidebar />
      <main className="page report-page">
        <div className="report-action-bar no-print">
          <button className="btn-text" onClick={() => navigate("/history")}>
            <ArrowLeft size={16} />
            Back to History
          </button>
          <div className="action-buttons">
            <button
              className="btn-icon"
              onClick={() => window.print()}
              title="Print / Save as PDF"
            >
              <Printer size={18} />
            </button>
            <button
              className="btn-icon"
              onClick={handleDownload}
              title="Download Markdown report"
            >
              <Download size={18} />
            </button>
          </div>
        </div>

        <article className="academic-paper">
          <header className="paper-header">
            <h1 className="paper-title">{content.title}</h1>
            <div className="paper-meta">
              <span className="meta-item">{content.domain}</span>
              <span className="meta-item">{content.date}</span>
            </div>
            {content.question && (
              <p className="paper-question">
                Research question: {content.question}
              </p>
            )}
          </header>

          <hr className="section-divider" />

          <section className="paper-section">
            <h2 className="section-heading">1. Clear Explanation</h2>
            {content.explanation.map((paragraph, index) => (
              <p className="section-body" key={`explanation-${index}`}>
                {renderCitedText(paragraph, content.references)}
              </p>
            ))}
          </section>

          <section className="paper-section">
            <h2 className="section-heading">2. Key Insights</h2>
            {content.insights.length ? (
              <ol className="findings-list">
                {content.insights.map((insight, index) => (
                  <li className="finding-item" key={`insight-${index}`}>
                    <span className="finding-marker" aria-hidden="true">
                      {index + 1}.
                    </span>
                    <div className="finding-text">
                      {renderCitedText(insight, content.references)}
                    </div>
                  </li>
                ))}
              </ol>
            ) : (
              <p className="section-body">
                No distinct, citation-supported insights were established.
              </p>
            )}
          </section>

          <section className="paper-section">
            <h2 className="section-heading">3. Conclusion</h2>
            <p className="section-body">
              {renderCitedText(content.conclusion, content.references)}
            </p>
          </section>

          <section className="paper-section references-section">
            <h2 className="section-heading">4. References</h2>
            {content.references.length ? (
              <ol className="references-list">
                {content.references.map((reference, index) => {
                  const url = safeHttpUrl(reference.url);
                  const authors = Array.isArray(reference.authors)
                    ? reference.authors.join(", ")
                    : getText(reference.authors);
                  const details = [
                    authors,
                    getText(reference.venue),
                    getText(reference.published_date),
                    getText(reference.publication_details),
                  ].filter(Boolean);

                  return (
                    <li
                      className="reference-item"
                      id={`reference-${reference.id}`}
                      key={reference.id || index}
                    >
                      <span className="ref-number">[{reference.id}]</span>
                      <div className="ref-content">
                        {url ? (
                          <a
                            href={url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="ref-title"
                          >
                            {reference.title}
                          </a>
                        ) : (
                          <span className="ref-title">{reference.title}</span>
                        )}
                        {details.length > 0 && (
                          <span className="ref-meta">
                            {" "} - {details.join("; ")}
                          </span>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ol>
            ) : (
              <p className="section-body">No sources were cited in the report.</p>
            )}
          </section>
        </article>
        <div style={{ height: "100px" }} />
      </main>
    </div>
  );
}
