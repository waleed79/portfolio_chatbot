// backend/ingest.js
import fs from "fs";
import path from "path";
import { createRequire } from "module";
import { pipeline } from "@xenova/transformers";

const require = createRequire(import.meta.url);

// Handle both export styles of pdf-parse
const pdfParseModule = require("pdf-parse");
const pdfParse =
  typeof pdfParseModule === "function"
    ? pdfParseModule
    : pdfParseModule?.default;

// pdf2json is CommonJS
const PDFParser = require("pdf2json");

// ------------- CONFIG -------------
const DATA_DIR = path.join(process.cwd(), "backend", "data");
const OUT_DIR = path.join(process.cwd(), "public", "data");
const OUTPUT_FILE = path.join(OUT_DIR, "embeddings.json");
const MODEL_NAME = "Xenova/all-MiniLM-L6-v2";
// ----------------------------------

// ---- extractors ----
async function extractWithPdfParse(buffer) {
  if (typeof pdfParse !== "function") {
    throw new Error("pdf-parse is not a function");
  }
  const res = await pdfParse(buffer);
  return (res.text || "").replace(/\s+/g, " ").trim();
}

function extractWithPdf2json(buffer) {
  return new Promise((resolve, reject) => {
    const pdfParser = new PDFParser(this, 1);
    pdfParser.on("pdfParser_dataError", err => reject(err?.parserError || err));
    pdfParser.on("pdfParser_dataReady", pdfData => {
      try {
        // getRawTextContent(): single string with spaces preserved
        const raw = pdfParser.getRawTextContent() || "";
        resolve(raw.replace(/\s+/g, " ").trim());
      } catch (e) {
        reject(e);
      }
    });
    pdfParser.parseBuffer(buffer);
  });
}

async function extractTextFromPDF(filePath) {
  const dataBuffer = fs.readFileSync(filePath);

  // 1) Try pdf-parse
  try {
    return await extractWithPdfParse(dataBuffer);
  } catch (e1) {
    console.warn(`  ↪ pdf-parse failed (${e1?.message || e1}). Falling back to pdf2json...`);
  }

  // 2) Fallback to pdf2json
  try {
    return await extractWithPdf2json(dataBuffer);
  } catch (e2) {
    console.error(`  ↪ pdf2json also failed (${e2?.message || e2}).`);
    throw new Error("Both PDF extractors failed for " + filePath);
  }
}

// ---- RAG helpers ----
function chunkText(text, chunkSize = 1200, overlap = 150) {
  const chunks = [];
  for (let i = 0; i < text.length; i += chunkSize - overlap) {
    chunks.push(text.slice(i, i + chunkSize));
  }
  return chunks;
}

async function embedTexts(texts, embedder) {
  const out = [];
  for (const t of texts) {
    const res = await embedder(t, { pooling: "mean", normalize: true });
    out.push(Array.from(res.data));
  }
  return out;
}

async function main() {
  console.log("📄 Loading PDFs from:", DATA_DIR);
  if (!fs.existsSync(DATA_DIR)) throw new Error(`Folder not found: ${DATA_DIR}`);

  const files = fs.readdirSync(DATA_DIR).filter(f => f.toLowerCase().endsWith(".pdf"));
  if (!files.length) throw new Error("No PDF files found in /backend/data");

  let allChunks = [];
  for (const file of files) {
    console.log(`➡️  Reading ${file}...`);
    const filePath = path.join(DATA_DIR, file);
    const text = await extractTextFromPDF(filePath);
    if (!text) {
      console.warn(`  ↪ No text extracted from ${file} (scanned/empty?). Skipping.`);
      continue;
    }
    const chunks = chunkText(text);
    chunks.forEach((chunk, i) => {
      allChunks.push({ id: `${file}_${i}`, file, order: i, text: chunk });
    });
  }

  if (!allChunks.length) throw new Error("No extractable text found in your PDFs.");

  console.log(`🧩 Total chunks: ${allChunks.length}`);
  console.log(`⚙️  Loading embedding model: ${MODEL_NAME}`);
  const embedder = await pipeline("feature-extraction", MODEL_NAME);

  console.log("🧠 Generating embeddings...");
  const vectors = await embedTexts(allChunks.map(c => c.text), embedder);

  const result = allChunks.map((c, i) => ({
    id: c.id,
    file: c.file,
    order: c.order,
    text: c.text,
    embedding: vectors[i],
  }));

  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.writeFileSync(OUTPUT_FILE, JSON.stringify(result));
  console.log(`✅ Done! Saved embeddings to ${OUTPUT_FILE}`);
}

main().catch(err => {
  console.error("❌ Error during ingestion:", err);
  process.exit(1);
});
