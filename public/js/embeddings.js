// public/js/embeddings.js
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.14.0";

// Force using remote models (not local paths that Vite would 404 to index.html)
env.allowLocalModels = false;

// Tell ONNX runtime where to load wasm files from (CDN)
env.backends.onnx.wasm.wasmPaths =
  "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.14.0/dist/";

let embedder;
export async function getEmbedder() {
  if (!embedder) {
    embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  }
  return embedder;
}

export async function embedQuery(text) {
  const model = await getEmbedder();
  const out = await model(text, { pooling: "mean", normalize: true });
  return Array.from(out.data);
}
