// Iridium chat running fully in the browser with onnxruntime-web.
// The model graph takes the whole token window (no KV cache) and returns
// next-token logits, so each new token re-reads the conversation.
// Model location: ?model=<base URL> (folder holding iridium.onnx or iridium.int8.onnx,
// tokenizer.json, config.json). Defaults to ./model/ next to this page.
(async function () {
  const $ = id => document.getElementById(id);
  const status = (t) => { $("status").textContent = t; };
  const params = new URLSearchParams(location.search);
  const base = (params.get("model") || "model/").replace(/\/?$/, "/");

  async function fetchCached(url, onProgress) {
    let cache = null;
    try { cache = await caches.open("iridium-v1"); } catch (_) {}
    if (cache) { const hit = await cache.match(url); if (hit) return new Uint8Array(await hit.arrayBuffer()); }
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const total = +res.headers.get("content-length") || 0;
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      onProgress && onProgress(got, total);
    }
    const buf = new Uint8Array(got); let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.length; }
    if (cache) { try { await cache.put(url, new Response(buf)); } catch (_) {} }
    return buf;
  }

  let cfg, tok, session, backend;
  try {
    cfg = await (await fetch(base + "config.json")).json();
    tok = new ByteBPE(await (await fetch(base + "tokenizer.json")).json());
    const file = params.get("file") || cfg.default_file || "iridium.onnx";
    const bytes = await fetchCached(base + file, (g, t) => {
      status(`Downloading ${file}: ${(g / 1e6).toFixed(0)}${t ? " / " + (t / 1e6).toFixed(0) : ""} MB`);
      if (t) $("bar").style.width = (100 * g / t).toFixed(1) + "%";
    });
    $("bar").style.width = "100%";
    ort.env.wasm.numThreads = self.crossOriginIsolated ? (navigator.hardwareConcurrency || 4) : 1;
    // WASM is the default: measured 4.7 tok/s single-threaded vs 0.7 on WebGPU, whose kernels re-specialise for every new sequence length. ?backend=webgpu to try it.
    const tries = params.get("backend") ? [params.get("backend"), "wasm"] : ["wasm"];
    for (const ep of tries) {
      try {
        status(`Starting model on ${ep.toUpperCase()}...`);
        session = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: "all" });
        backend = ep; break;
      } catch (e) { console.warn(`backend ${ep} failed`, e); }
    }
    if (!session) throw new Error("no backend could load the model");
  } catch (e) {
    status("Failed to load: " + e.message); console.error(e); return;
  }
  status(`Ready on ${backend.toUpperCase()} (${cfg.n_loops} loop${cfg.n_loops > 1 ? "s" : ""}, context ${cfg.max_seq_len})`);
  $("input").disabled = false; $("send").disabled = false; $("input").focus();

  const OFF = cfg.text_offset, STOP = new Set(cfg.stop_ids);
  let history = []; // {role, text}

  function buildIds(turns) {
    // Layout from iridium/runtime/chat.py: BOS, then per turn ROLE + text, assistant turns end with EOS;
    // a trailing ASSISTANT marker opens the reply.
    const role = { user: cfg.user, assistant: cfg.assistant, system: cfg.system };
    const ids = [cfg.bos];
    for (const t of turns) {
      ids.push(role[t.role]);
      for (const id of tok.encode(t.text)) ids.push(id + OFF);
      if (t.role === "assistant") ids.push(cfg.stop_ids[0]);
    }
    ids.push(cfg.assistant);
    return ids;
  }

  function pick(logits, emitted) {
    const n = logits.length;
    const l = new Float32Array(logits);
    const rep = +$("rep").value || 1;
    for (const id of new Set(emitted)) l[id] = l[id] > 0 ? l[id] / rep : l[id] * rep;
    for (let i = 0; i < OFF; i++) if (!STOP.has(i)) l[i] = -Infinity; // other control ids are never text
    if (!$("sample").checked) { let b = 0; for (let i = 1; i < n; i++) if (l[i] > l[b]) b = i; return b; }
    const temp = Math.max(0.05, +$("temp").value || 0.7), topp = +$("topp").value || 1;
    let max = -Infinity; for (let i = 0; i < n; i++) if (l[i] > max) max = l[i];
    const idx = [], p = [];
    let sum = 0;
    for (let i = 0; i < n; i++) { const e = Math.exp((l[i] - max) / temp); if (e > 1e-8) { idx.push(i); p.push(e); sum += e; } }
    const order = idx.map((_, k) => k).sort((a, b) => p[b] - p[a]);
    let acc = 0; const keep = [];
    for (const k of order) { keep.push(k); acc += p[k] / sum; if (topp > 0 && acc >= topp) break; }
    let ks = 0; for (const k of keep) ks += p[k];
    let r = Math.random() * ks;
    for (const k of keep) { r -= p[k]; if (r <= 0) return idx[k]; }
    return idx[keep[keep.length - 1]];
  }

  function bubble(cls, text) {
    const d = document.createElement("div"); d.className = "msg " + cls; d.textContent = text;
    $("log").appendChild(d); $("log").scrollTop = $("log").scrollHeight; return d;
  }

  async function reply(userText) {
    history.push({ role: "user", text: userText });
    const maxNew = Math.min(512, +$("maxnew").value || 120);
    let ids = buildIds(history);
    while (ids.length + maxNew > cfg.max_seq_len && history.length > 1) { history.shift(); ids = buildIds(history); }
    if (ids.length + maxNew > cfg.max_seq_len) ids = [cfg.bos, ...ids.slice(ids.length - (cfg.max_seq_len - maxNew - 1))];
    const out = bubble("assistant", "...");
    const gen = [];
    const t0 = performance.now();
    for (let step = 0; step < maxNew; step++) {
      const all = ids.concat(gen);
      const input = new ort.Tensor("int64", BigInt64Array.from(all, BigInt), [1, all.length]);
      const res = await session.run({ ids: input });
      const next = pick(res.logits.data, gen);
      if (STOP.has(next)) break;
      gen.push(next);
      out.textContent = tok.decode(gen.filter(i => i >= OFF).map(i => i - OFF));
      $("log").scrollTop = $("log").scrollHeight;
      const dt = (performance.now() - t0) / 1000;
      status(`Generating on ${backend.toUpperCase()}: ${gen.length} tokens, ${(gen.length / dt).toFixed(1)} tok/s`);
    }
    const dt = (performance.now() - t0) / 1000;
    const text = tok.decode(gen.filter(i => i >= OFF).map(i => i - OFF));
    out.textContent = text || "(empty reply)";
    const m = document.createElement("div"); m.className = "meta";
    m.textContent = `${gen.length} tokens | ${(gen.length / dt).toFixed(1)} tok/s | ${backend}`;
    $("log").appendChild(m);
    history.push({ role: "assistant", text });
    status(`Ready on ${backend.toUpperCase()}`);
  }

  let busy = false;
  $("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("input").value.trim();
    if (!text || busy) return;
    busy = true; $("send").disabled = true; $("input").value = "";
    bubble("user", text);
    try { await reply(text); } catch (err) { console.error(err); status("Error: " + err.message); }
    busy = false; $("send").disabled = false; $("input").focus();
  });
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("form").requestSubmit(); }
  });
  $("clear").addEventListener("click", () => { history = []; $("log").innerHTML = ""; });
})();
