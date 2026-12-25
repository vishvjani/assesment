import React from "react";
import { X, AlertTriangle, CheckCircle2, Calendar, Layers, Link2 } from "lucide-react";

export default function ArticleDrawer({ article, onClose, onSelectArticle }) {
  if (!article) return null;

  return (
    <div className="drawer-overlay" onClick={onClose}>
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12 }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
              <span className="pill pill-blue mono">{article.article_id}</span>
              {article.is_outdated ? (
                <span className="pill pill-amber">
                  <AlertTriangle size={12} /> OUTDATED
                </span>
              ) : (
                <span className="pill pill-green">
                  <CheckCircle2 size={12} /> ACTIVE
                </span>
              )}
            </div>
            <h2 style={{ margin: 0, fontSize: 19, letterSpacing: "-0.01em" }}>{article.title}</h2>
          </div>
          <button className="btn" onClick={onClose} style={{ padding: "6px 9px" }} title="Close">
            <X size={16} />
          </button>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: 12, fontSize: 12, color: "var(--text-muted)" }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <Calendar size={13} /> Last updated: <strong style={{ color: "var(--text)" }}>{article.last_updated}</strong>
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <Layers size={13} /> Strategy: <span className="mono">{article.chunk_strategy}</span>
          </span>
        </div>

        {article.is_outdated && (
          <div
            className="panel"
            style={{
              margin: 0,
              borderColor: "rgba(245, 158, 11, 0.5)",
              background: "rgba(245, 158, 11, 0.08)",
              padding: 12,
              fontSize: 13,
            }}
          >
            <strong style={{ color: "#fcd34d" }}>Superseded Article Warning:</strong> This article is
            automatically excluded from active answers and replaced by{" "}
            <button
              className="article-link"
              onClick={() => onSelectArticle && onSelectArticle(article.superseded_by)}
            >
              {article.superseded_by}
            </button>
            {article.supersession_reason && (
              <div style={{ marginTop: 6, fontSize: 11.5, color: "var(--text-muted)" }}>
                Reason: {article.supersession_reason}
              </div>
            )}
          </div>
        )}

        <div>
          <div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6 }}>
            Source Article Body
          </div>
          <div className="drawer-body">{article.content}</div>
        </div>

        {article.cross_refs && article.cross_refs.length > 0 && (
          <div>
            <div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)", marginBottom: 6, display: "flex", alignItems: "center", gap: 5 }}>
              <Link2 size={13} /> Cross-Referenced Articles
            </div>
            <div>
              {article.cross_refs.map((ref) => (
                <button
                  key={ref}
                  className="article-link"
                  onClick={() => onSelectArticle && onSelectArticle(ref)}
                >
                  {ref}
                </button>
              ))}
            </div>
          </div>
        )}

        <div style={{ fontSize: 11, color: "var(--text-dim)", fontFamily: "var(--font-mono)", marginTop: "auto" }}>
          SHA-256: {article.sha256 ? article.sha256.slice(0, 24) + "…" : "n/a"} · ~{article.token_estimate} tokens
        </div>
      </div>
    </div>
  );
}
