import React, { useEffect, useMemo, useState } from "react";
import { Download, Play, Loader2 } from "lucide-react";
import { api } from "../api.js";

const STATUS_FILTERS = ["all", "answered", "policy_refusal", "live_data_redirect", "unanswered", "blocked"];

export default function EvalView({ onSelectArticle }) {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");

  useEffect(() => {
    api
      .latestEvaluation()
      .then(setSummary)
      .catch(() => setSummary(null));
  }, []);

  async function runEval() {
    setLoading(true);
    setError("");
    try {
      const data = await api.runEvaluation();
      setSummary(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const filteredItems = useMemo(() => {
    if (!summary) return [];
    const q = query.trim().toLowerCase();
    return summary.items.filter((it) => {
      if (filter !== "all" && it.status !== filter) return false;
      if (!q) return true;
      return (
        it.id.toLowerCase().includes(q) ||
        it.question.toLowerCase().includes(q) ||
        it.answer.toLowerCase().includes(q) ||
        it.article_ids.join(";").toLowerCase().includes(q)
      );
    });
  }, [summary, filter, query]);

  const badgeClass = (status) => {
    if (status === "answered") return "pill-green";
    if (status === "policy_refusal") return "pill-amber";
    if (status === "live_data_redirect") return "pill-blue";
    if (status === "blocked") return "pill-red";
    return "pill-slate";
  };

  return (
    <div className="content-scroll">
      <div className="toolbar">
        <div>
          <span style={{ fontSize: 13, color: "var(--text-muted)" }}>
            {summary
              ? `Last run: ${new Date(summary.generated_at).toLocaleString()} · P95 ${summary.p95_latency_ms} ms`
              : "Run the full 60-question evaluation to generate answers.csv (note: local CPU Ollama takes ~10-20s per question; cloud LLM credits speed this up to <1s)."}
          </span>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          {summary && (
            <a className="btn" href={api.answersCsvUrl} download="answers.csv">
              <Download size={14} /> Download answers.csv
            </a>
          )}
          <button className="btn btn-primary" onClick={runEval} disabled={loading}>
            {loading ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
            {loading ? "Running 60 Questions…" : "Run 60-Q Evaluation"}
          </button>
        </div>
      </div>

      {error && (
        <div className="panel" style={{ borderColor: "var(--rose)", color: "#fca5a5" }}>
          {error}
        </div>
      )}

      {summary && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Total Questions</div>
              <div className="kpi-value">{summary.total_questions}</div>
              <div className="kpi-sub">from questions.csv</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Answered (Grounded)</div>
              <div className="kpi-value" style={{ color: "var(--emerald)" }}>
                {summary.answered_count}
              </div>
              <div className="kpi-sub">
                incl. {summary.status_breakdown.policy_refusal || 0} policy refusals
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Could Not Answer</div>
              <div className="kpi-value" style={{ color: "var(--amber)" }}>
                {summary.could_not_answer_count}
              </div>
              <div className="kpi-sub">
                {summary.status_breakdown.unanswered || 0} not covered ·{" "}
                {summary.status_breakdown.blocked || 0} blocked
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Outdated Citations</div>
              <div
                className="kpi-value"
                style={{ color: summary.outdated_citations_count === 0 ? "var(--emerald)" : "var(--rose)" }}
              >
                {summary.outdated_citations_count}
              </div>
              <div className="kpi-sub">target: 0 (A02/A09/A29 blocked)</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Avg Latency</div>
              <div className="kpi-value">{summary.avg_latency_ms}</div>
              <div className="kpi-sub">ms · P95: {summary.p95_latency_ms} ms</div>
            </div>
          </div>

          <div className="toolbar">
            <input
              className="search-input"
              placeholder="Search Q-id, question, answer, article..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <div className="filter-pills">
              {STATUS_FILTERS.map((f) => (
                <button
                  key={f}
                  className={`filter-btn ${filter === f ? "active" : ""}`}
                  onClick={() => setFilter(f)}
                >
                  {f} {f === "all" ? `(${summary.total_questions})` : `(${summary.status_breakdown[f] || 0})`}
                </button>
              ))}
            </div>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th style={{ width: 64 }}>ID</th>
                  <th style={{ width: "26%" }}>Question</th>
                  <th>Bot Answer</th>
                  <th style={{ width: 120 }}>Articles</th>
                  <th style={{ width: 120 }}>Status</th>
                  <th style={{ width: 100 }}>Provider</th>
                </tr>
              </thead>
              <tbody>
                {filteredItems.map((it) => (
                  <tr key={it.id}>
                    <td className="mono" style={{ fontWeight: 600 }}>{it.id}</td>
                    <td>{it.question}</td>
                    <td style={{ lineHeight: 1.45 }}>{it.answer}</td>
                    <td>
                      {it.article_ids.length > 0 ? (
                        it.article_ids.map((aid) => (
                          <button
                            key={aid}
                            className="article-link"
                            onClick={() => onSelectArticle(aid)}
                          >
                            {aid}
                          </button>
                        ))
                      ) : (
                        <span style={{ color: "var(--text-dim)" }}>—</span>
                      )}
                    </td>
                    <td>
                      <span className={`pill ${badgeClass(it.status)}`}>{it.status}</span>
                    </td>
                    <td className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                      {it.provider}
                      <br />
                      {it.latency_ms} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
