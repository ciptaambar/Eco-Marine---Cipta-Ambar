/**
 * Modul Asisten Percakapan Sustainable AI (EcoMind) dengan streaming token alami,
 * memori multi-turn, dan penghitung konsumsi energi sesi.
 */

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatInlineMarkdown(escapedText) {
  return escapedText
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>");
}

export function renderMarkdownSafe(rawText) {
  const escaped = escapeHtml(rawText);
  const lines = escaped.split(/\r?\n/);
  const blocks = [];
  let listType = null; // "ul" | "ol"
  let listItems = [];

  const flushList = () => {
    if (listType && listItems.length) {
      blocks.push(`<${listType}>${listItems.join("")}</${listType}>`);
    }
    listType = null;
    listItems = [];
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      flushList();
      continue;
    }
    if (trimmed === "---") {
      flushList();
      blocks.push("<hr />");
      continue;
    }
    const ulMatch = trimmed.match(/^[-•]\s+(.+)$/);
    if (ulMatch) {
      if (listType !== "ul") flushList();
      listType = "ul";
      listItems.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
      continue;
    }
    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (listType !== "ol") flushList();
      listType = "ol";
      listItems.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
      continue;
    }
    flushList();
    blocks.push(`<p>${formatInlineMarkdown(trimmed)}</p>`);
  }
  flushList();
  return blocks.join("");
}

export function initGreenChat({ apiFetch, showToast }) {
  const els = {
    messages: document.getElementById("chat-messages"),
    form: document.getElementById("chat-form"),
    input: document.getElementById("chat-input"),
    sendBtn: document.getElementById("chat-send-btn"),
    stopBtn: document.getElementById("chat-stop-btn"),
    resetBtn: document.getElementById("chat-reset-btn"),
    starters: document.getElementById("chat-starter-chips"),
    sessionEnergy: document.getElementById("chat-session-energy"),
    modeBadge: document.getElementById("chat-mode-badge"),
    settingsBtn: document.getElementById("chat-settings-btn"),
    settingsDialog: document.getElementById("dialog-ai-settings"),
    settingsForm: document.getElementById("form-ai-settings"),
    providerSelect: document.getElementById("ai-provider-select"),
    modelInput: document.getElementById("ai-model-id"),
    ollamaUrlWrap: document.getElementById("ai-ollama-url-wrap"),
    ollamaUrlInput: document.getElementById("ai-ollama-url"),
    apiKeyWrap: document.getElementById("ai-api-key-wrap"),
    apiKeyInput: document.getElementById("ai-api-key"),
  };

  if (!els.messages || !els.form) return;

  const chatState = {
    history: [], // [{ role: "user"|"assistant", content: string }]
    provider: "local_slm",
    modelId: "",
    apiKey: "",
    ollamaUrl: "http://127.0.0.1:11434",
    sessionEnergyMwh: 0,
    sessionBaselineMwh: 0,
    streamingTimer: null,
    isBusy: false,
  };

  function updateSessionSummary() {
    if (!els.sessionEnergy) return;
    if (chatState.sessionEnergyMwh <= 0) {
      els.sessionEnergy.textContent = "Energi sesi: 0.000 mWh";
      return;
    }
    const saved = Math.max(
      0,
      ((chatState.sessionBaselineMwh - chatState.sessionEnergyMwh) /
        Math.max(0.001, chatState.sessionBaselineMwh)) *
        100
    ).toFixed(1);
    els.sessionEnergy.textContent = `Energi sesi: ${chatState.sessionEnergyMwh.toFixed(3)} mWh (hemat ${saved}%)`;
  }

  function updateModeBadge() {
    if (!els.modeBadge) return;
    if (chatState.provider === "ollama") {
      els.modeBadge.textContent = `Ollama Lokal (${chatState.modelId || "llama3.2:1b"})`;
    } else if (chatState.provider === "gemini") {
      els.modeBadge.textContent = `Gemini API (${chatState.modelId || "gemini-2.0-flash"})`;
    } else {
      els.modeBadge.textContent = "EcoMind-SLM Lokal · Hemat 99,9% Energi";
    }
  }

  function scrollToBottom() {
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function setBusy(busy) {
    chatState.isBusy = busy;
    els.sendBtn.hidden = busy;
    els.stopBtn.hidden = !busy;
    els.input.disabled = false;
  }

  function stopStreaming(finalizePartial = true) {
    if (chatState.streamingTimer) {
      clearInterval(chatState.streamingTimer);
      chatState.streamingTimer = null;
    }
    const activeBubble = els.messages.querySelector(".chat-msg.is-streaming");
    if (activeBubble) {
      activeBubble.classList.remove("is-streaming");
      const metaEl = activeBubble.querySelector(".chat-msg-meta");
      if (metaEl) metaEl.hidden = false;
      const sugEl = activeBubble.querySelector(".chat-followups");
      if (sugEl && finalizePartial) sugEl.hidden = false;
    }
    setBusy(false);
  }

  function appendUserBubble(text) {
    const wrap = document.createElement("div");
    wrap.className = "chat-msg is-user";
    wrap.innerHTML = `
      <div class="chat-bubble user-bubble">
        <div class="chat-text">${renderMarkdownSafe(text)}</div>
      </div>
    `;
    els.messages.appendChild(wrap);
    scrollToBottom();
  }

  function appendWelcomeMessage() {
    els.messages.innerHTML = "";
    const welcome =
      "Halo! Saya **EcoMind**, asisten AI di AquaGreen AI.\n\n" +
      "Anda bisa bertanya dengan bahasa santai seperti asisten AI pada umumnya — mulai dari **pertanyaan umum** (*apa itu AI, Green Computing, perubahan iklim, tips kurangi plastik, hitung cepat*), sampai **kondisi data polusi laut & efisiensi sistem saat ini**.";
    const wrap = document.createElement("div");
    wrap.className = "chat-msg is-assistant";
    wrap.innerHTML = `
      <div class="chat-avatar" aria-hidden="true">AI</div>
      <div class="chat-bubble assistant-bubble">
        <div class="chat-text">${renderMarkdownSafe(welcome)}</div>
        <div class="chat-msg-meta tabular-nums">
          <span>EcoMind-SLM-RAG · Siap digunakan offline &amp; hemat energi</span>
        </div>
      </div>
    `;
    els.messages.appendChild(wrap);
  }

  function renderThinkingBubble() {
    const wrap = document.createElement("div");
    wrap.className = "chat-msg is-assistant is-thinking";
    wrap.innerHTML = `
      <div class="chat-avatar" aria-hidden="true">AI</div>
      <div class="chat-bubble assistant-bubble">
        <div class="thinking-dots" aria-label="Sedang memproses">
          <span></span><span></span><span></span>
          <span class="thinking-label">Menganalisis telemetri &amp; konteks...</span>
        </div>
      </div>
    `;
    els.messages.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function streamAssistantReply(targetBubble, data) {
    targetBubble.classList.remove("is-thinking");
    targetBubble.classList.add("is-streaming");

    const m = data.metrics || {};
    const suggestions = data.suggestions || [];
    const sources = data.sources || [];

    const followupHtml = suggestions.length
      ? `<div class="chat-followups" hidden>${suggestions
          .map((s) => `<button type="button" class="chip-btn" data-prompt="${escapeHtml(s)}">${escapeHtml(s)}</button>`)
          .join("")}</div>`
      : "";

    const sourceBadge = sources.length ? `Sumber: ${escapeHtml(sources.join(" · "))}` : "";
    const metaLine = `${escapeHtml(m.model_name || "EcoMind-SLM")} · ${m.latency_ms ?? 0} ms · ${m.energy_mwh ?? 0} mWh (hemat ${m.energy_saved_pct ?? 99.9}% vs Cloud LLM)`;

    targetBubble.innerHTML = `
      <div class="chat-avatar" aria-hidden="true">AI</div>
      <div class="chat-bubble assistant-bubble">
        <div class="chat-text"></div>
        <div class="chat-msg-meta tabular-nums" hidden>
          <div>${metaLine}</div>
          ${sourceBadge ? `<div class="chat-sources">${sourceBadge}</div>` : ""}
        </div>
        ${followupHtml}
      </div>
    `;

    const textContainer = targetBubble.querySelector(".chat-text");
    const tokens = data.reply.split(/(\s+)/);
    let idx = 0;
    let built = "";

    // Pastikan seluruh reply juga langsung masuk history
    chatState.history.push({ role: "assistant", content: data.reply });
    chatState.sessionEnergyMwh += Number(m.energy_mwh || 0);
    chatState.sessionBaselineMwh += Number(m.cloud_llm_baseline_mwh || 300);
    updateSessionSummary();

    const stepSize = Math.max(2, Math.ceil(tokens.length / 45));
    chatState.streamingTimer = setInterval(() => {
      for (let s = 0; s < stepSize && idx < tokens.length; s++) {
        built += tokens[idx];
        idx += 1;
      }
      textContainer.innerHTML = renderMarkdownSafe(built) + (idx < tokens.length ? '<span class="stream-cursor"></span>' : "");
      scrollToBottom();

      if (idx >= tokens.length) {
        stopStreaming(true);
      }
    }, 20);
  }

  async function sendMessage(rawText) {
    const text = rawText.trim();
    if (!text) return;
    if (chatState.isBusy) {
      stopStreaming(true);
    }

    // Hapus saran tindak lanjut lama agar tetap rapi
    els.messages.querySelectorAll(".chat-followups").forEach((el) => el.remove());

    appendUserBubble(text);
    const historySnapshot = chatState.history.slice(-8);
    chatState.history.push({ role: "user", content: text });

    els.input.value = "";
    els.input.style.height = "auto";
    setBusy(true);
    const thinkingEl = renderThinkingBubble();

    try {
      const payload = {
        message: text,
        history: historySnapshot,
        provider: chatState.provider,
        model_id: chatState.modelId || null,
        api_key: chatState.apiKey || null,
        ollama_url: chatState.ollamaUrl || "http://127.0.0.1:11434",
      };
      const res = await apiFetch("/api/green-chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      streamAssistantReply(thinkingEl, res);
    } catch (err) {
      thinkingEl.remove();
      setBusy(false);
      showToast(`Gagal memproses pertanyaan AI: ${err.message}`, true);
    }
  }

  function syncSettingsVisibility() {
    if (!els.providerSelect) return;
    const p = els.providerSelect.value;
    els.ollamaUrlWrap.hidden = p !== "ollama";
    els.apiKeyWrap.hidden = p !== "gemini";
    if (p === "local_slm") {
      els.modelInput.placeholder = "EcoMind-SLM-RAG (otomatis)";
    } else if (p === "ollama") {
      els.modelInput.placeholder = "llama3.2:1b atau qwen2.5:3b";
    } else {
      els.modelInput.placeholder = "gemini-2.0-flash";
    }
  }

  // Event bindings
  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(els.input.value);
  });

  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(els.input.value);
    }
  });

  els.input.addEventListener("input", () => {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(130, els.input.scrollHeight)}px`;
  });

  els.stopBtn.addEventListener("click", () => stopStreaming(true));

  els.resetBtn.addEventListener("click", () => {
    stopStreaming(false);
    chatState.history = [];
    chatState.sessionEnergyMwh = 0;
    chatState.sessionBaselineMwh = 0;
    updateSessionSummary();
    appendWelcomeMessage();
    showToast("Percakapan Sustainable AI direset.");
  });

  const handlePromptClick = (e) => {
    const btn = e.target.closest("[data-prompt]");
    if (!btn) return;
    sendMessage(btn.dataset.prompt);
  };
  els.starters?.addEventListener("click", handlePromptClick);
  els.messages.addEventListener("click", handlePromptClick);

  els.settingsBtn?.addEventListener("click", () => {
    els.providerSelect.value = chatState.provider;
    els.modelInput.value = chatState.modelId;
    els.ollamaUrlInput.value = chatState.ollamaUrl;
    els.apiKeyInput.value = chatState.apiKey;
    syncSettingsVisibility();
    els.settingsDialog.showModal();
  });

  els.providerSelect?.addEventListener("change", syncSettingsVisibility);

  els.settingsForm?.addEventListener("submit", (e) => {
    e.preventDefault();
    chatState.provider = els.providerSelect.value;
    chatState.modelId = els.modelInput.value.trim();
    chatState.ollamaUrl = els.ollamaUrlInput.value.trim() || "http://127.0.0.1:11434";
    chatState.apiKey = els.apiKeyInput.value.trim();
    updateModeBadge();
    els.settingsDialog.close();
    showToast(`Mode AI diubah ke ${els.modeBadge.textContent}`);
  });

  updateModeBadge();
  updateSessionSummary();
  appendWelcomeMessage();
}
