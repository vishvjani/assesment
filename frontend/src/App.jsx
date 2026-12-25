import React, { useEffect, useState } from "react";
import { MessageSquare, BarChart3, BookOpen, Shield, Wifi } from "lucide-react";
import { api } from "./api.js";
import ChatView from "./components/ChatView.jsx";
import EvalView from "./components/EvalView.jsx";
import ArticlesView from "./components/ArticlesView.jsx";
import SecurityView from "./components/SecurityView.jsx";
import ArticleDrawer from "./components/ArticleDrawer.jsx";

const TABS = [
  { id: "chat", label: "Help Centre Chat", icon: MessageSquare, title: "Customer Chat Assistant", sub: "Grounded answers with verified citations & 5-layer guardrails" },
  { id: "eval", label: "60-Q Evaluation", icon: BarChart3, title: "60-Question Benchmark", sub: "Batch evaluation report, accuracy audit, and answers.csv export" },
  { id: "articles", label: "Knowledge Base (40)", icon: BookOpen, title: "Help Centre Articles", sub: "Automatic outdated-article detection & cross-reference audit" },
  { id: "security", label: "Security & Health", icon: Shield, title: "Guardrails & System Health", sub: "Vector DB, Dual-LLM circuit breakers, cache & red-team suite" },
];

export default function App() {
  const [tab, setTab] = useState("chat");
  const [health, setHealth] = useState(null);
  const [selectedArticle, setSelectedArticle] = useState(null);

  const refreshHealth = () => {
    api.health().then(setHealth).catch(() => setHealth(null));
  };

  useEffect(() => {
    refreshHealth();
  }, []);

  async function openArticle(articleId) {
    try {
      const art = await api.getArticle(articleId);
      setSelectedArticle(art);
    } catch {
      // ignore missing
    }
  }

  const activeMeta = TABS.find((t) => t.id === tab);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <Wifi size={20} />
          </div>
          <div>
            <div className="brand-title">Hearth Fibre</div>
            <div className="brand-sub">Hybrid RAG Answer Bot</div>
          </div>
        </div>

        <nav className="nav-list">
          {TABS.map((t) => {
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                className={`nav-btn ${tab === t.id ? "active" : ""}`}
                onClick={() => setTab(t.id)}
              >
                <Icon size={17} />
                {t.label}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-status">
          <div className="status-row">
            <span>API</span>
            <span className="status-val">
              <span className={`dot ${health ? "green" : "red"}`} />
              {health ? "online" : "offline"}
            </span>
          </div>
          <div className="status-row">
            <span>Vector DB</span>
            <span className="status-val">
              {health?.vector_backend === "pinecone" ? "Pinecone" : "Hybrid Local"}
            </span>
          </div>
          <div className="status-row">
            <span>Articles</span>
            <span className="status-val">
              {health ? `${health.articles_active} act / ${health.articles_outdated} old` : "—"}
            </span>
          </div>
          <div className="status-row">
            <span>LLM</span>
            <span className="status-val">
              {health?.llm_providers?.fallback?.enabled
                ? "Groq"
                : health?.llm_providers?.primary?.enabled
                ? health.llm_providers.primary.model.split(":")[0]
                : "Offline"}
            </span>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div>
            <h1>{activeMeta.title}</h1>
            <p>{activeMeta.sub}</p>
          </div>
          <span className="pill pill-green">5-Layer Guardrails ON</span>
        </header>

        {tab === "chat" && <ChatView onSelectArticle={openArticle} />}
        {tab === "eval" && <EvalView onSelectArticle={openArticle} />}
        {tab === "articles" && (
          <ArticlesView onSelectArticle={openArticle} onHealthRefresh={refreshHealth} />
        )}
        {tab === "security" && <SecurityView health={health} onHealthRefresh={refreshHealth} />}
      </main>

      <ArticleDrawer
        article={selectedArticle}
        onClose={() => setSelectedArticle(null)}
        onSelectArticle={openArticle}
      />
    </div>
  );
}
