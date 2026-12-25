import React, { useEffect, useMemo, useState } from "react";
import { RefreshCw, AlertTriangle, CheckCircle2 } from "lucide-react";
import { api } from "../api.js";

export default function ArticlesView({ onSelectArticle, onHealthRefresh }) {
  const [articles, setArticles] = useState([]);
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [ingesting, setIngesting] = useState(false);

  async function load() {
    const data = await api.listArticles();
    setArticles(data);
  }

  useEffect(() => {
    load();
  }, []);

  async function reingest() {
    setIngesting(true);
    try {
      await api.ingest();
      await load();
      onHealthRefresh && onHealthRefresh();
    } finally {
      setIngesting(false);
    }
  }

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return articles.filter((a) => {
      if (filter === "active" && a.is_outdated) return false;
      if (filter === "outdated" && !a.is_outdated) return false;
      if (!q) return true;
      return (
        a.article_id.toLowerCase().includes(q) ||
        a.title.toLowerCase().includes(q) ||
        a.content.toLowerCase().includes(q)
      );
    });
  }, [articles, filter, query]);

  const outdatedCount = articles.filter((a) => a.is_outdated).length;

  return (
    <div className="content-scroll">
      <div className="toolbar">
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
          <input
            className="search-input"
            placeholder="Search articles by ID, title, or text..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="filter-pills">
            <button className={`filter-btn ${filter === "all" ? "active" : ""}`} onClick={() => setFilter("all")}>
              All ({articles.length})
            </button>
            <button className={`filter-btn ${filter === "active" ? "active" : ""}`} onClick={() => setFilter("active")}>
              Active ({articles.length - outdatedCount})
            </button>
            <button className={`filter-btn ${filter === "outdated" ? "active" : ""}`} onClick={() => setFilter("outdated")}>
              Outdated ({outdatedCount})
            </button>
          </div>
        </div>
        <button className="btn" onClick={reingest} disabled={ingesting}>
          <RefreshCw size={14} /> {ingesting ? "Re-indexing…" : "Re-run Ingestion"}
        </button>
      </div>

      <div className="articles-grid">
        {filtered.map((a) => (
          <div
            key={a.article_id}
            className={`article-card ${a.is_outdated ? "outdated" : ""}`}
            onClick={() => onSelectArticle(a.article_id)}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="pill pill-blue mono">{a.article_id}</span>
              {a.is_outdated ? (
                <span className="pill pill-amber">
                  <AlertTriangle size={11} /> Superseded by {a.superseded_by}
                </span>
              ) : (
                <span className="pill pill-green">
                  <CheckCircle2 size={11} /> Active
                </span>
              )}
            </div>
            <h3>{a.title}</h3>
            <div className="article-preview">{a.content}</div>
            <div style={{ marginTop: "auto", display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--text-dim)", fontFamily: "var(--font-mono)" }}>
              <span>upd {a.last_updated}</span>
              <span>{a.chunk_strategy === "whole_article_contextual" ? "whole-article" : "split"}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
