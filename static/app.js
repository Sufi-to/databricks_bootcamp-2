const $ = (selector) => document.querySelector(selector);

const state = {
  locationCount: 0,
};

const elements = {
  healthBadge: $("#healthBadge"),
  locationRows: $("#locationRows"),
  locationTemplate: $("#locationRowTemplate"),
  addLocationBtn: $("#addLocationBtn"),
  syncForm: $("#syncForm"),
  syncButton: $("#syncButton"),
  syncMessage: $("#syncMessage"),
  syncLimit: $("#syncLimit"),
  searchForm: $("#searchForm"),
  searchButton: $("#searchButton"),
  searchMessage: $("#searchMessage"),
  searchQuery: $("#searchQuery"),
  sourceType: $("#sourceType"),
  topK: $("#topK"),
  resultsList: $("#resultsList"),
  resultMeta: $("#resultMeta"),
  refreshDocumentsBtn: $("#refreshDocumentsBtn"),
  documentsBody: $("#documentsBody"),
  statDocuments: $("#statDocuments"),
  statForecasts: $("#statForecasts"),
  statAlerts: $("#statAlerts"),
  statEmbeddings: $("#statEmbeddings"),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? String(value)
    : new Intl.DateTimeFormat(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      }).format(date);
}

function showMessage(element, text, kind = "info") {
  element.textContent = text;
  element.className = `message ${kind}`;
}

function hideMessage(element) {
  element.className = "message hidden";
  element.textContent = "";
}

function setLoading(button, loading) {
  button.disabled = loading;
  button.classList.toggle("loading", loading);
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  let data;
  try {
    data = await response.json();
  } catch {
    data = { error: `Unexpected response (${response.status})` };
  }
  if (!response.ok) {
    const error = new Error(data.error || data.message || `Request failed (${response.status})`);
    error.data = data;
    throw error;
  }
  return data;
}

function addLocation(values = {}) {
  const fragment = elements.locationTemplate.content.cloneNode(true);
  const row = fragment.querySelector(".location-row");
  row.dataset.rowId = String(++state.locationCount);

  row.querySelector('[data-field="name"]').value = values.name || "";
  row.querySelector('[data-field="lat"]').value = values.lat ?? "";
  row.querySelector('[data-field="lon"]').value = values.lon ?? "";

  row.querySelector(".remove-location").addEventListener("click", () => {
    if (elements.locationRows.children.length <= 1) {
      showMessage(elements.syncMessage, "Keep at least one location row.", "info");
      return;
    }
    row.remove();
  });

  elements.locationRows.appendChild(fragment);
}

function getLocationsFromForm() {
  return [...elements.locationRows.querySelectorAll(".location-row")].map((row) => {
    const name = row.querySelector('[data-field="name"]').value.trim();
    const lat = Number(row.querySelector('[data-field="lat"]').value);
    const lon = Number(row.querySelector('[data-field="lon"]').value);
    return { name, lat, lon };
  });
}

async function checkHealth() {
  try {
    await fetchJson("/healthz");
    elements.healthBadge.className = "status-pill ok";
    elements.healthBadge.innerHTML = '<span class="status-dot"></span>App online';
  } catch {
    elements.healthBadge.className = "status-pill error";
    elements.healthBadge.innerHTML = '<span class="status-dot"></span>App error';
  }
}

async function loadStats() {
  try {
    const data = await fetchJson("/weather/stats");
    elements.statDocuments.textContent = Number(data.documents || 0).toLocaleString();
    elements.statForecasts.textContent = Number(data.forecasts || 0).toLocaleString();
    elements.statAlerts.textContent = Number(data.alerts || 0).toLocaleString();
    elements.statEmbeddings.textContent = Number(data.embeddings || 0).toLocaleString();
  } catch {
    [elements.statDocuments, elements.statForecasts, elements.statAlerts, elements.statEmbeddings]
      .forEach((el) => (el.textContent = "—"));
  }
}

async function loadDocuments() {
  elements.documentsBody.innerHTML = '<tr><td colspan="5" class="table-empty">Loading documents…</td></tr>';
  try {
    const documents = await fetchJson("/weather/documents?limit=20");
    if (!Array.isArray(documents) || documents.length === 0) {
      elements.documentsBody.innerHTML = '<tr><td colspan="5" class="table-empty">No weather documents yet. Sync a location to get started.</td></tr>';
      return;
    }

    elements.documentsBody.innerHTML = documents.map((doc) => {
      const source = escapeHtml(doc.source_type || "unknown");
      const narrative = String(doc.narrative_text || "");
      const preview = narrative.length > 180 ? `${narrative.slice(0, 180)}…` : narrative;
      return `
        <tr>
          <td><span class="badge ${source}">${source}</span></td>
          <td>${escapeHtml(doc.location)}</td>
          <td>${escapeHtml(doc.headline || "—")}</td>
          <td>${escapeHtml(formatDate(doc.effective_at))}</td>
          <td class="preview-cell">${escapeHtml(preview || "—")}</td>
        </tr>
      `;
    }).join("");
  } catch (error) {
    elements.documentsBody.innerHTML = `<tr><td colspan="5" class="table-empty">${escapeHtml(error.message)}</td></tr>`;
  }
}

function renderResults(data) {
  const results = Array.isArray(data.results) ? data.results : [];
  elements.resultMeta.textContent = `${results.length} result${results.length === 1 ? "" : "s"} · ${data.model || "MiniLM"}`;

  if (results.length === 0) {
    elements.resultsList.innerHTML = `
      <div class="empty-state">
        <div class="empty-icon">⌕</div>
        <h3>No matches returned</h3>
        <p>${escapeHtml(data.message || "Try another query, or verify that weather embeddings have been created.")}</p>
      </div>`;
    return;
  }

  elements.resultsList.innerHTML = results.map((result, index) => {
    const score = Number(result.similarity);
    const percent = Number.isFinite(score) ? `${Math.round(score * 100)}%` : "—";
    const source = escapeHtml(result.source_type || "unknown");
    return `
      <article class="result-card">
        <div class="score-box">
          <span class="score-number">${percent}</span>
          <span class="score-label">similarity</span>
        </div>
        <div>
          <div class="result-topline">
            <h3 class="result-title">${index + 1}. ${escapeHtml(result.headline || "Weather match")}</h3>
            <span class="result-location">${escapeHtml(result.location || "Unknown location")}</span>
          </div>
          <div class="badges">
            <span class="badge ${source}">${source}</span>
            <span class="badge">chunk ${escapeHtml(result.chunk_index ?? 0)}</span>
            ${result.effective_at ? `<span class="badge">${escapeHtml(formatDate(result.effective_at))}</span>` : ""}
          </div>
          <p class="result-text">${escapeHtml(result.chunk_text || "")}</p>
        </div>
      </article>`;
  }).join("");
}

elements.addLocationBtn.addEventListener("click", () => addLocation());

elements.syncForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideMessage(elements.syncMessage);

  const locations = getLocationsFromForm();
  const invalid = locations.some((item) => !item.name || !Number.isFinite(item.lat) || !Number.isFinite(item.lon));
  if (invalid) {
    showMessage(elements.syncMessage, "Enter a name, latitude, and longitude for every location.", "error");
    return;
  }

  setLoading(elements.syncButton, true);
  try {
    const data = await fetchJson("/weather/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        locations,
        limit: Number(elements.syncLimit.value || 50),
      }),
    });

    const warning = Array.isArray(data.errors) && data.errors.length
      ? ` ${data.errors.length} location(s) returned warnings.`
      : "";
    showMessage(
      elements.syncMessage,
      `Synced ${data.synced ?? 0} document(s).${warning} Run the embedding job next.`,
      data.synced > 0 ? "success" : "info"
    );
    await Promise.all([loadStats(), loadDocuments()]);
  } catch (error) {
    showMessage(elements.syncMessage, error.message, "error");
  } finally {
    setLoading(elements.syncButton, false);
  }
});

elements.searchForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  hideMessage(elements.searchMessage);
  const query = elements.searchQuery.value.trim();
  if (!query) return;

  setLoading(elements.searchButton, true);
  elements.resultMeta.textContent = "Searching Lakebase vectors…";

  const payload = {
    query,
    top_k: Number(elements.topK.value || 5),
  };
  if (elements.sourceType.value) payload.source_type = elements.sourceType.value;

  try {
    const data = await fetchJson("/weather/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderResults(data);
    if (data.message) showMessage(elements.searchMessage, data.message, "info");
  } catch (error) {
    showMessage(elements.searchMessage, error.message, "error");
    elements.resultMeta.textContent = "Search failed";
  } finally {
    setLoading(elements.searchButton, false);
  }
});

document.querySelectorAll("[data-query]").forEach((button) => {
  button.addEventListener("click", () => {
    elements.searchQuery.value = button.dataset.query;
    elements.searchQuery.focus();
  });
});

elements.refreshDocumentsBtn.addEventListener("click", async () => {
  await Promise.all([loadStats(), loadDocuments()]);
});

addLocation({ name: "Chicago, IL", lat: 41.8781, lon: -87.6298 });
addLocation({ name: "Austin, TX", lat: 30.2672, lon: -97.7431 });
checkHealth();
loadStats();
loadDocuments();
