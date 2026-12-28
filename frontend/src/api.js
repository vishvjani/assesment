const API_BASE = "/api";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => request("/health"),
  chat: (question, include_outdated_audit = false, conversation_history = []) =>
    request("/chat", {
      method: "POST",
      body: JSON.stringify({ question, include_outdated_audit, conversation_history }),
    }),
  listArticles: () => request("/articles"),
  getArticle: (id) => request(`/articles/${encodeURIComponent(id)}`),
  ingest: () => request("/ingest", { method: "POST" }),
  runEvaluation: () => request("/evaluate", { method: "POST" }),
  latestEvaluation: () => request("/evaluate/latest"),
  runRedTeam: () => request("/security/redteam", { method: "POST" }),
  answersCsvUrl: `${API_BASE}/evaluate/csv`,
};
