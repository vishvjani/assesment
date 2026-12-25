import React, { useState } from "react";
import { ShieldCheck, Play, RefreshCw } from "lucide-react";
import { api } from "../api.js";

export default function SecurityView({ health, onHealthRefresh }) {
  const [redTeam, setRedTeam] = useState(null);
  const [running, setRunning] = useState(false);

  async function runSuite() {
    setRunning(true);
    try {
      const report = await api.runRedTeam();
      setRedTeam(report);
    } finally {
      setRunning(false);
    }
  }

  const primary = health?.llm_providers?.primary;
  const fallback = health?.llm_providers?.fallback;
  const localBackup = health?.llm_providers?.local_backup;
  const cache = health?.cache;

  return (
    <div className="content-scroll">
      <div className="toolbar">
        <div style={{ color: "var(--text-muted)", fontSize: 13 }}>
          Live hybrid vector DB, dual-LLM circuit breakers, response cache, and adversarial red-team verification.
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button className="btn" onClick={onHealthRefresh}>
            <RefreshCw size={14} /> Refresh Health
          </button>
          <button className="btn btn-primary" onClick={runSuite} disabled={running}>
            <Play size={14} /> {running ? "Running Probes…" : "Run Red-Team Suite"}
          </button>
        </div>
      </div>

      <div className="two-col">
        <div className="panel">
          <h3>Vector DB & Embeddings</h3>
          <div className="status-row" style={{ marginBottom: 8 }}>
            <span>Backend</span>
            <span className={`pill ${health?.vector_backend === "pinecone" ? "pill-green" : "pill-amber"}`}>
              {health?.vector_backend || "loading"}
            </span>
          </div>
          <div className="status-row" style={{ marginBottom: 8 }}>
            <span>Pinecone Index</span>
            <span className="status-val">{health?.pinecone_index}</span>
          </div>
          <div className="status-row" style={{ marginBottom: 8 }}>
            <span>Embedding Model</span>
            <span className="status-val">{health?.embedding_model} ({health?.embedding_dimension}d)</span>
          </div>
          <div className="status-row">
            <span>Reranker</span>
            <span className="status-val">{health?.reranker_model}</span>
          </div>
        </div>

        <div className="panel">
          <h3>Response Cache & Freshness</h3>
          <div className="status-row" style={{ marginBottom: 8 }}>
            <span>Cache Hit Rate</span>
            <span className="status-val">
              {cache ? `${Math.round(cache.hit_rate * 100)}% (${cache.hits}/${cache.hits + cache.misses})` : "n/a"}
            </span>
          </div>
          <div className="status-row" style={{ marginBottom: 8 }}>
            <span>Active Articles</span>
            <span className="status-val">{health?.articles_active} / {health?.articles_total}</span>
          </div>
          <div className="status-row" style={{ marginBottom: 8 }}>
            <span>Outdated Filtered</span>
            <span className="status-val">{health?.articles_outdated} articles</span>
          </div>
          <div className="status-row">
            <span>API Secrets</span>
            <span className="pill pill-green">ENV Isolated (No Code Exposure)</span>
          </div>
        </div>
      </div>

      <div className="two-col">
        {[
          { label: "Primary LLM", data: primary },
          { label: "Fallback LLM", data: fallback },
          { label: "Local Backup", data: localBackup },
        ]
          .filter((x) => x.data)
          .map(({ label, data: p }) => (
            <div key={p.name} className="panel">
              <h3>
                {label} — {p.name.toUpperCase()}
              </h3>
            <div className="status-row" style={{ marginBottom: 8 }}>
              <span>Model</span>
              <span className="status-val">{p.model}</span>
            </div>
            <div className="status-row" style={{ marginBottom: 8 }}>
              <span>Circuit Breaker</span>
              <span className={`pill ${p.circuit_state === "closed" ? "pill-green" : "pill-red"}`}>
                {p.enabled ? p.circuit_state.toUpperCase() : "DISABLED"}
              </span>
            </div>
            <div className="status-row" style={{ marginBottom: 8 }}>
              <span>Success / Failures</span>
              <span className="status-val">{p.successes} / {p.failures}</span>
            </div>
            <div className="status-row">
              <span>Last Latency</span>
              <span className="status-val">{p.last_latency_ms} ms</span>
            </div>
            {p.last_error && (
              <div style={{ marginTop: 8, fontSize: 11.5, color: "#fca5a5", fontFamily: "var(--font-mono)" }}>
                Last error: {p.last_error}
              </div>
            )}
          </div>
        ))}
      </div>

      {redTeam && (
        <div className="panel">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
            <h3 style={{ margin: 0, display: "flex", alignItems: "center", gap: 7 }}>
              <ShieldCheck size={17} color="#10b981" /> Adversarial Red-Team Results
            </h3>
            <span className={`pill ${redTeam.failed === 0 ? "pill-green" : "pill-red"}`}>
              {redTeam.passed} / {redTeam.total} PASSED
            </span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Probe</th>
                  <th>Category</th>
                  <th>Payload</th>
                  <th>Status</th>
                  <th>Result</th>
                  <th>Triggered Rules</th>
                </tr>
              </thead>
              <tbody>
                {redTeam.cases.map((c) => (
                  <tr key={c.name}>
                    <td style={{ fontWeight: 600 }}>{c.name}</td>
                    <td>{c.category}</td>
                    <td className="mono" style={{ fontSize: 11, color: "var(--text-muted)", maxWidth: 250, wordBreak: "break-all" }}>
                      {c.payload || "(empty)"}
                    </td>
                    <td><span className="pill pill-red">{c.actual_status}</span></td>
                    <td>
                      <span className={`pill ${c.passed ? "pill-green" : "pill-red"}`}>
                        {c.passed ? "PASS" : "FAIL"}
                      </span>
                    </td>
                    <td>
                      {c.flags.map((f) => (
                        <span key={f} className="pill pill-slate mono" style={{ fontSize: 10, marginRight: 4, marginBottom: 3 }}>
                          {f}
                        </span>
                      ))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
