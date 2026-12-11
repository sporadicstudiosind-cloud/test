// Minimal byte-level BPE (GPT-2 style) that reads a Hugging Face tokenizer.json.
// Matches tokenizers' ByteLevel pre-tokenizer (add_prefix_space=false) + BPE model.
(function () {
  function bytesToUnicode() {
    const bs = [];
    for (let i = 33; i <= 126; i++) bs.push(i);
    for (let i = 161; i <= 172; i++) bs.push(i);
    for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    const enc = {}, dec = {};
    bs.forEach((b, i) => { enc[b] = String.fromCharCode(cs[i]); dec[String.fromCharCode(cs[i])] = b; });
    return { enc, dec };
  }
  const PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  class ByteBPE {
    constructor(json) {
      const m = json.model;
      this.vocab = m.vocab;
      this.inv = [];
      for (const [t, id] of Object.entries(this.vocab)) this.inv[id] = t;
      this.ranks = new Map();
      m.merges.forEach((mg, i) => {
        const pair = Array.isArray(mg) ? mg : mg.split(" ");
        this.ranks.set(pair[0] + "\u0000" + pair[1], i);
      });
      const { enc, dec } = bytesToUnicode();
      this.byteEnc = enc; this.byteDec = dec;
      this.cache = new Map();
      this.te = new TextEncoder(); this.td = new TextDecoder("utf-8", { fatal: false });
      const pre = json.pre_tokenizer;
      this.useRegex = !(pre && pre.use_regex === false);
    }
    bpe(word) {
      if (this.cache.has(word)) return this.cache.get(word);
      let parts = Array.from(word);
      while (parts.length > 1) {
        let best = -1, bestRank = Infinity;
        for (let i = 0; i < parts.length - 1; i++) {
          const r = this.ranks.get(parts[i] + "\u0000" + parts[i + 1]);
          if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
        }
        if (best < 0) break;
        parts = parts.slice(0, best).concat([parts[best] + parts[best + 1]], parts.slice(best + 2));
      }
      const ids = parts.map(p => this.vocab[p]);
      this.cache.set(word, ids);
      return ids;
    }
    encode(text) {
      const out = [];
      const pieces = this.useRegex ? (text.match(PAT) || []) : [text];
      for (const piece of pieces) {
        let mapped = "";
        for (const b of this.te.encode(piece)) mapped += this.byteEnc[b];
        for (const id of this.bpe(mapped)) if (id !== undefined) out.push(id);
      }
      return out;
    }
    decode(ids) {
      const bytes = [];
      for (const id of ids) {
        const t = this.inv[id];
        if (t === undefined) continue;
        for (const ch of t) { const b = this.byteDec[ch]; if (b !== undefined) bytes.push(b); }
      }
      return this.td.decode(new Uint8Array(bytes));
    }
  }
  window.ByteBPE = ByteBPE;
})();
