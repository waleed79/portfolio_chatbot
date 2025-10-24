// backend/server.js
import fs from "fs";
import path from "path";
import express from "express";
import cors from "cors";
import { pipeline } from "@xenova/transformers";

// ---------- config ----------
const PORT = 8787;
const EMB_PATH = path.join(process.cwd(), "public", "data", "embeddings.json");
const TOP_K = 8;
// ----------------------------

const app = express();
app.use(cors());
app.use(express.json({ limit: "2mb" }));

// Load corpus
const corpus = JSON.parse(fs.readFileSync(EMB_PATH, "utf8"));
const vecs = corpus.map((c) => Float32Array.from(c.embedding));

// Cosine helpers
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function norm(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s); }
function cosineSim(a, b) { return dot(a, b) / (norm(a) * norm(b) + 1e-8); }

// Load embedder once (Node will download weights on first run)
let embedderPromise = null;
function getEmbedder() {
  if (!embedderPromise) {
    console.log("⚙️  Loading embedding model: Xenova/all-MiniLM-L6-v2");
    embedderPromise = pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  }
  return embedderPromise;
}

// Legacy /search if you still want to post an embedding directly
app.post("/search", (req, res) => {
  try {
    const { queryEmbedding, topK = TOP_K } = req.body;
    if (!queryEmbedding) return res.status(400).json({ error: "Missing queryEmbedding" });
    const q = Float32Array.from(queryEmbedding);
    const scored = vecs.map((v, i) => ({ i, score: cosineSim(q, v) }))
                       .sort((a, b) => b.score - a.score)
                       .slice(0, topK)
                       .map(({ i, score }) => ({ ...corpus[i], score }));
    res.json({ hits: scored });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: "search failed" });
  }
});

// ---------- STRONGER CLEANUP & GROUPING ----------

// Was stricter; keep contact/headers blocked:
const CONTACT_NOISE = /(email|e-mail|linkedin|github|google scholar|research interests|phone|address)/i;

// Still block obvious catalog sections, but don't over-match:
const SKILL_NOISE =
  /(technical\s*skills|skills\s*:|tools\s*:|technologies\s*:|frameworks\s*:|libraries\s*:|databases\s*:|cloud\s*:|project management\s*:|development\s*:|certifications\s*:|awards\s*:|interests\s*:)/i;

// Heuristic: lots of commas => catalog, but allow a few
function looksLikeList(x) {
  const commas = (x.match(/,/g) || []).length;
  const words = x.split(/\s+/).length || 1;
  return commas >= 4 && commas / words > 0.08;
}

// Broaden to include typical ML verbs + nouns
const ACTION_VERBS =
  /\b(built|developed|designed|implemented|created|led|launched|deployed|integrated|automated|optimized|fine[-\s]?tuned|researched|conducted|analy[sz]ed|improved|taught|mentored|evaluated|prototyped|engineered|migrated|refactored|trained|benchmarked|devised|orchestrated|owned|predicted|classified|clustered|regress(ed|ion)|inference|feature\s+engineer(ing)?|data\s+pipeline|model|dataset|embedding|transformer|gradient\s+boost(ing|er)?|random\s+forest|xgboost|lstm|bert|rag)\b/i;

const MONTHS = /\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b/i;

function normalizeText(s) {
  if (!s) return "";
  let t = s.normalize("NFKC");

  // remove control chars
  t = t.replace(/[\u0000-\u001F\u007F-\u009F]/g, " ");

  // strip bullets/odd glyphs observed in your sample
  t = t.replace(/[•·◦■◆▶►▪●\u00B7\u2022\u25AA\u25CF\u25E6÷¬­]/g, " ");

  // de-hyphenate linebreak splits: "authentica-\n tion" => "authentication"
  t = t.replace(/(\w)-\s+(\w)/g, "$1$2");

  // collapse whitespace
  t = t.replace(/\s+/g, " ").trim();

  return t;
}

function splitGoodSentences(t) {
  const parts = t.split(/(?<=[.?!])\s+/);

  return parts.filter(x => {
    const s = x.trim();

    // relax: allow 30..300 chars
    if (!s || s.length < 30 || s.length > 300) return false;

    // allow quotes/dashes at start, not only A–Z
    if (!/^[A-Z0-9"'(]/.test(s)) return false;

    if (CONTACT_NOISE.test(s)) return false;
    if (SKILL_NOISE.test(s)) return false;
    if (looksLikeList(s)) return false;

    // *either* action verb present OR contains typical ML nouns
    if (!ACTION_VERBS.test(s)) return false;

    // avoid dangling and/&
    if (/[&]\s*$|\band\s*$/i.test(s)) return false;

    return true;
  }).map(s => s.replace(/\s*[:;,\-–—]\s*$/, "").replace(/\s+$/, ""));
}


// try to extract a reasonable title/heading
function extractTitle(t) {
  // candidates: up to colon, or before a date span, or first period
  let head = t.split(/(?::|-)\s|(?=\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b)|\./)[0].trim();

  // remove obvious noise heads
  if (CONTACT_NOISE.test(head) || SKILL_NOISE.test(head) || looksLikeList(head)) {
    head = "";
  }

  // fallback: first 6–12 words
  if (head.length < 6 || head.length > 80) {
    head = t.split(" ").slice(0, 12).join(" ").trim();
  }

  // prefer heads that look like roles/projects or contain a date hint
  const hasDate = MONTHS.test(t);
  const looksLikeTitle = /^[A-Z][A-Za-z0-9/&+().,\- ]+$/.test(head);
  if (!looksLikeTitle && !hasDate) return "";

  return head;
}

function uniqCaseInsensitive(arr) {
  const seen = new Set();
  const out = [];
  for (const x of arr) {
    const k = x.toLowerCase();
    if (!seen.has(k)) { seen.add(k); out.push(x); }
  }
  return out;
}

function keyFromTitle(s) {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function ensurePeriod(s) {
  return /[.?!]$/.test(s) ? s : s + ".";
}

// -------- enhanced /ask: embed, filter, group, format --------
app.post("/ask", async (req, res) => {
  try {
    const { query, topK = TOP_K } = req.body;
    if (!query || !query.trim()) return res.status(400).json({ error: "Missing query" });

    const embedder = await getEmbedder();
    const out = await embedder(query, { pooling: "mean", normalize: true });
    const q = Float32Array.from(out.data);

    // retrieve more than needed to allow filters to drop junk
    const scored = vecs.map((v, i) => ({ i, score: cosineSim(q, v) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, Math.max(40, topK + 20)); // was ~20


    const groups = new Map();

    for (const { i } of scored) {
      let t = normalizeText(corpus[i].text || "");
      if (!t) continue;

      // immediate section-level skips
      if (CONTACT_NOISE.test(t) || SKILL_NOISE.test(t) || looksLikeList(t)) continue;

      const title = extractTitle(t);
      if (!title) continue;

      const sentences = splitGoodSentences(t);
      if (!sentences.length) continue;

      const key = keyFromTitle(title);
      if (!groups.has(key)) groups.set(key, { title, bullets: [] });

      // keep at most 2 strong bullets from this chunk
      groups.get(key).bullets.push(...sentences.slice(0, 2));
    }

    // finalize groups: dedupe, cap to 3 bullets, ensure punctuation
    const sections = [];
    for (const g of groups.values()) {
      let bullets = uniqCaseInsensitive(g.bullets)
        .map(ensurePeriod)
        .slice(0, 3);

      // drop groups that still look like skills/tool catalogs
      bullets = bullets.filter(b => !SKILL_NOISE.test(b) && !looksLikeList(b));
      if (!bullets.length) continue;

      sections.push({ title: g.title, bullets });
    }

    // prefer groups that mention months/dates (experiences) and have more bullets
    sections.sort((a, b) => {
      const aScore = (MONTHS.test(a.title) ? 1 : 0) + a.bullets.length;
      const bScore = (MONTHS.test(b.title) ? 1 : 0) + b.bullets.length;
      return bScore - aScore;
    });

    // send top 5 tidy groups
    // --- Fallback if filters dropped everything ---
if (!sections.length) {
  // Build a simple section from the top hits, cleaned & deduped.
  const seen = new Set();
  const bullets = [];
  for (const { i } of scored.slice(0, 8)) {
    const raw = corpus[i].text || "";
    const t = normalizeText(raw);
    if (!t || CONTACT_NOISE.test(t) || SKILL_NOISE.test(t) || looksLikeList(t)) continue;

    // take first decent sentence, otherwise use a trimmed snippet
    const good = splitGoodSentences(t)[0] || t.slice(0, 240);
    const k = good.toLowerCase();
    if (good.length < 30 || seen.has(k)) continue;
    seen.add(k);
    bullets.push(good.endsWith(".") ? good : good + ".");
    if (bullets.length >= 5) break;
  }

  if (bullets.length) {
    const fallback = [{ title: "Relevant ML experience & projects", bullets }];
    return res.json({ sections: fallback });
  }
}


    res.json({ sections: sections.slice(0, 5) });
  } catch (e) {
    console.error("ASK error:", e);
    res.status(500).json({ error: "ask failed" });
  }
});



app.listen(PORT, () => {
  console.log(`🔎 RAG API running on http://localhost:${PORT}`);
});
