// public/js/chat.js
const API_URL = "http://localhost:8787";

function $(s){ return document.querySelector(s); }

// --- helpers to clean/format snippets ---
function cleanText(raw) {
  if (!raw) return "";

  let t = raw;

  // Normalize unicode and strip control chars
  t = t.normalize("NFKC").replace(/[\u0000-\u001F\u007F-\u009F]/g, " ");

  // Remove common PDF artifacts / bullets / weird symbols you showed
  t = t.replace(/[•·◦■◆▶►▪●\u00B7\u2022\u25AA\u25CF\u25E6]/g, " ");
  t = t.replace(/[÷¬­]/g, " "); // odd glyphs seen in your sample

  // Join hyphenated line breaks: "authentica-\n tion" -> "authentication"
  t = t.replace(/(\w)-\s+(\w)/g, "$1$2");

  // Collapse multiple spaces/newlines
  t = t.replace(/\s+/g, " ").trim();

  return t;
}

// Cut to a nice boundary around ~220–280 chars
function snippet(text, max = 260) {
  if (text.length <= max) return text;
  // try to end at last period before limit
  const cut = text.slice(0, max);
  const lastDot = Math.max(cut.lastIndexOf(". "), cut.lastIndexOf("! "), cut.lastIndexOf("? "));
  if (lastDot > 120) return cut.slice(0, lastDot + 1);
  // else end at last space
  const lastSpace = cut.lastIndexOf(" ");
  return cut.slice(0, Math.max(180, lastSpace)) + "…";
}

function renderHits(hits) {
  if (!hits?.length) return "I couldn’t find anything relevant in the documents.";

  // clean each chunk first
  const cleaned = hits.map(h => ({
    ...h,
    text: cleanText(h.text)
  }));

  // crude but effective: detect titles by capitalized words + date patterns
  const groups = [];
  let current = null;

  for (const h of cleaned) {
    const isTitle = /^[A-Z][A-Za-z0-9/&+\- ]{3,60}$/.test(h.text.split(/[.:]/)[0].trim()) ||
                    /\b(20\d{2}|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b/.test(h.text);
    if (isTitle || !current) {
      current = { title: h.text.split(/[.:]/)[0].trim(), bullets: [] };
      groups.push(current);
    }
    current.bullets.push(snippet(h.text));
  }

  const html = groups
    .map(g => {
      const bullets = g.bullets
        .slice(0, 3)
        .map(b => `<li>${b}</li>`)
        .join("");
      return `<div class="mb-4"><h4 class="font-semibold text-base mb-1">${g.title}</h4><ul class="list-disc pl-5 text-sm">${bullets}</ul></div>`;
    })
    .join("");

  return `<div class="space-y-2">${html}</div>`;
}


// --- talk to backend ---
async function ask(question){
  const resp = await fetch("http://localhost:8787/ask", {
    method: "POST",
    headers: { "Content-Type":"application/json" },
    body: JSON.stringify({ query: question, topK: 8 })
  });
  if (!resp.ok) throw new Error(`API ${resp.status}`);
  const data = await resp.json();
  return renderSections(data.sections || []);
}

function renderSections(sections) {
  if (!sections.length) return "I couldn’t find anything relevant.";

  const html = sections.map(sec => {
    const items = sec.bullets.map(b => `<li>${b}</li>`).join("");
    return `
      <div class="mb-4">
        <h4 class="font-semibold text-base mb-1">${sec.title}</h4>
        <ul class="list-disc pl-5 text-sm">${items}</ul>
      </div>
    `;
  }).join("");

  return `<div class="space-y-2">${html}</div>`;
}


export function initChat(){
  const input = $('input[placeholder="Ask about my CV..."]');
  const sendBtn = document.querySelector('button.flex.items-center.justify-center.h-11.w-11');
  const chatWin = document.querySelector(".h-96");

  const addBot = (html) => {
    const wrap = document.createElement("div");
    wrap.className = "flex items-end gap-3 chat-bubble-bot";
    wrap.innerHTML = `<div class="bg-gray-200 dark:bg-[#223c49] p-4 rounded-lg rounded-bl-none">
      <p class="text-sm text-gray-800 dark:text-gray-200 whitespace-pre-wrap"></p>
    </div>`;
    // allow HTML list
    wrap.querySelector("p").innerHTML = html;
    chatWin.appendChild(wrap); chatWin.scrollTop = chatWin.scrollHeight;
  };
  const addUser = (t) => {
    const wrap = document.createElement("div");
    wrap.className = "flex items-end gap-3 justify-end chat-bubble-user";
    wrap.innerHTML = `<div class="bg-primary p-4 rounded-lg rounded-br-none">
      <p class="text-sm text-white"></p></div>`;
    wrap.querySelector("p").textContent = t;
    chatWin.appendChild(wrap); chatWin.scrollTop = chatWin.scrollHeight;
  };

  async function onSend(){
    const q = (input.value || "").trim();
    if (!q) return;
    addUser(q); input.value = ""; addBot("Thinking…");
    try {
      const ansHTML = await ask(q);
      chatWin.lastElementChild.querySelector("p").innerHTML = ansHTML;
    } catch (e) {
      console.error(e);
      chatWin.lastElementChild.querySelector("p").textContent = "Sorry, something went wrong.";
    }
  }

  sendBtn.addEventListener("click", onSend);
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") onSend(); });
}
