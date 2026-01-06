import os
import re
import json
import time
import uuid
from threading import Lock
from typing import List, Dict, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

from google import genai  # google-genai SDK


load_dotenv()

# ---------------------------
# Config
# ---------------------------
SITE_URL = os.getenv("SITE_URL", "https://dataky.net").strip()
BRAND_NAME = os.getenv("BRAND_NAME", "Dataky").strip()
CTA_URL = os.getenv("CTA_URL", SITE_URL).strip()
HUMAN_WHATSAPP_URL = os.getenv("HUMAN_WHATSAPP_URL", "").strip()

MAX_PAGES = 80  # puedes subirlo a 200+ si quieres
INDEX_PATH = "data/index.joblib"
EXTRA_KB_PATH = "kb_extra.txt"

# Gemini client (toma GEMINI_API_KEY del entorno)
client = genai.Client()

app = FastAPI(title="Dataky Chatbot")


# ---------------------------
# Memoria simple por sesión (RAM)
# ---------------------------
SESSIONS: Dict[str, Dict] = {}
SESS_LOCK = Lock()
MAX_SESSIONS = 500  # evita crecer infinito
MAX_HISTORY_ITEMS = 12  # mensajes guardados por sesión


def get_session(session_id: str | None) -> tuple[str, Dict]:
    if not session_id:
        session_id = uuid.uuid4().hex

    with SESS_LOCK:
        if session_id not in SESSIONS:
            # limpieza básica si se llena
            if len(SESSIONS) >= MAX_SESSIONS:
                # borra cualquiera (MVP). Si quieres LRU real luego lo hacemos.
                key = next(iter(SESSIONS.keys()))
                del SESSIONS[key]

            SESSIONS[session_id] = {
                "history": [],            # [{"role":"user"/"assistant","content":"..."}]
                "last_product_url": None  # último /product/ detectado
            }
        return session_id, SESSIONS[session_id]


def push_history(session: Dict, role: str, content: str):
    session["history"].append({"role": role, "content": content})
    if len(session["history"]) > MAX_HISTORY_ITEMS:
        session["history"] = session["history"][-MAX_HISTORY_ITEMS:]


def format_history(session: Dict, max_items: int = 8) -> str:
    hist = session.get("history", [])[-max_items:]
    lines = []
    for m in hist:
        who = "Usuario" if m["role"] == "user" else "Asistente"
        lines.append(f"{who}: {m['content']}")
    return "\n".join(lines)


def extract_product_url(text: str) -> str | None:
    # intenta extraer un link de producto de la respuesta del modelo
    m = re.search(r"(https?://[^\s]+/product/[^\s\)\]]+)", text, re.IGNORECASE)
    if m:
        return m.group(1).rstrip(".,;")
    return None


# ---------------------------
# Utilidades Web / Index
# ---------------------------
def _fetch(url: str, timeout: int = 25) -> str:
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "DatakyBot/1.0"})
    r.raise_for_status()
    return r.text


def _clean_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _html_to_text(html: str) -> Tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else ""
    main = soup.find("main") or soup.find("article") or soup.body
    text = main.get_text(" ", strip=True) if main else soup.get_text(" ", strip=True)
    return title, _clean_text(text)


def _is_same_domain(url: str, base: str) -> bool:
    return urlparse(url).netloc == urlparse(base).netloc


def _try_sitemaps(base: str) -> List[str]:
    """
    WordPress / SEO plugins suelen exponer:
    - /wp-sitemap.xml (core)
    - /sitemap.xml o /sitemap_index.xml
    """
    candidates = [
        urljoin(base.rstrip("/") + "/", "wp-sitemap.xml"),
        urljoin(base.rstrip("/") + "/", "sitemap.xml"),
        urljoin(base.rstrip("/") + "/", "sitemap_index.xml"),
    ]

    for sm_url in candidates:
        try:
            xml = _fetch(sm_url)
            soup = BeautifulSoup(xml, "xml")
            locs = [loc.get_text(strip=True) for loc in soup.find_all("loc")]
            if not locs:
                continue

            # Sitemap index -> expandimos sub-sitemaps
            if any(u.endswith(".xml") for u in locs) and len(locs) < 8000:
                urls = []
                for sub in locs[:30]:  # limita para no demorarte demasiado
                    try:
                        sub_xml = _fetch(sub)
                        sub_soup = BeautifulSoup(sub_xml, "xml")
                        urls.extend([loc.get_text(strip=True) for loc in sub_soup.find_all("loc")])
                    except Exception:
                        pass
                locs = urls

            locs = [u for u in locs if _is_same_domain(u, base)]
            return sorted(set(locs))
        except Exception:
            continue

    return []


def _load_extra_kb() -> str:
    if os.path.exists(EXTRA_KB_PATH):
        with open(EXTRA_KB_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""


def build_index() -> Dict:
    urls = _try_sitemaps(SITE_URL)
    docs = []

    if urls:
        urls = urls[:MAX_PAGES]
        for i, url in enumerate(urls, 1):
            try:
                html = _fetch(url)
                title, text = _html_to_text(html)
                if len(text) < 250:
                    continue
                docs.append({"url": url, "title": title, "text": text})
                time.sleep(0.2)
            except Exception:
                pass

    # base extra (ventas/FAQ interna)
    extra = _load_extra_kb()
    if extra:
        docs.append({"url": "kb_extra", "title": "Base de conocimiento extra", "text": extra})

    if not docs:
        docs = [{"url": "kb", "title": "KB", "text": f"{BRAND_NAME}: soporte y ventas. Agrega contenido en kb_extra.txt."}]

    texts = [f"{d['title']}\n{d['text']}" for d in docs]

    vectorizer = TfidfVectorizer(lowercase=True, max_features=50000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)
    X = normalize(X)

    os.makedirs("data", exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "X": X, "docs": docs}, INDEX_PATH)

    return {"docs_count": len(docs), "has_sitemap": bool(urls), "max_pages": MAX_PAGES}


def ensure_index() -> Dict:
    if not os.path.exists(INDEX_PATH):
        return build_index()
    return {"loaded": True}


def retrieve(question: str, k: int = 4) -> List[Dict]:
    data = joblib.load(INDEX_PATH)
    vectorizer = data["vectorizer"]
    X = data["X"]
    docs = data["docs"]

    q = vectorizer.transform([question])
    sims = cosine_similarity(q, X).flatten()
    top_idx = sims.argsort()[::-1][:k]

    out = []
    for idx in top_idx:
        d = docs[idx]
        out.append({
            "score": float(sims[idx]),
            "url": d["url"],
            "title": d["title"],
            "text": d["text"][:1800],
        })
    return out


# ---------------------------
# Chat logic (con memoria)
# ---------------------------
def generate_answer(question: str, session: Dict) -> Dict:
    q_lower = question.lower().strip()

    wants_link = any(
        key in q_lower for key in [
            "link de compra", "enlace de compra", "link para comprar", "enlace para comprar",
            "dame el link", "pásame el link", "pasame el link", "link directo", "checkout",
            "comprar", "pagar"
        ]
    )

    # 1) Regla: si pide link de compra y ya hay un producto guardado -> devuelve ese link
    if wants_link and session.get("last_product_url"):
        url = session["last_product_url"]
        answer_text = (
            f"✅ Claro. Aquí tienes el enlace directo de compra:\n\n{url}\n\n"
            f"👉 Contacto: {CTA_URL}\n" +
            (f"💬 WhatsApp: {HUMAN_WHATSAPP_URL}\n" if HUMAN_WHATSAPP_URL else "")
        )
        push_history(session, "user", question)
        push_history(session, "assistant", answer_text)
        return {"answer": answer_text, "sources": [url]}

    # 1.1) Si pide link pero no sabemos cuál producto -> pedir precisión (sin inventar)
    if wants_link and not session.get("last_product_url"):
        answer_text = (
            "Puedo pasarte el link de compra ✅\n\n"
            "Solo dime el **nombre exacto del producto** o dime: “el último que mencionaste”."
            "\n\n"
            f"👉 Contacto: {CTA_URL}\n" +
            (f"💬 WhatsApp: {HUMAN_WHATSAPP_URL}\n" if HUMAN_WHATSAPP_URL else "")
        )
        push_history(session, "user", question)
        push_history(session, "assistant", answer_text)
        return {"answer": answer_text, "sources": []}

    # 2) Retrieval + prompt con historial
    history_block = format_history(session)
    ctx = retrieve(question, k=4)

    sources = [c["url"] for c in ctx if c["url"].startswith("http")]

    # Si el retrieval trae una página de producto, guárdala como “último producto”
    for c in ctx:
        if "/product/" in c["url"]:
            session["last_product_url"] = c["url"]
            break

    context_block = "\n\n".join(
        [f"[Fuente {i+1}] {c['title']}\nURL: {c['url']}\nContenido: {c['text']}"
         for i, c in enumerate(ctx)]
    )

    prompt = f"""
Eres un chatbot de {BRAND_NAME} para ventas + soporte.
Objetivo: responder dudas y convertir en lead (WhatsApp o contacto) sin ser spam.

REGLAS:
- Usa SOLO el contenido de FUENTES. Si algo no aparece, di: "No lo veo en el sitio" y pregunta 1 dato para aclarar.
- Mantén coherencia con el HISTORIAL: si el usuario pide "el link", se refiere al último producto mencionado.
- No inventes precios, nombres de productos, descuentos, enlaces ni condiciones.
- Responde en español, estilo premium, claro y directo.
- Termina con 1 CTA suave.

HISTORIAL:
{history_block}

FUENTES:
{context_block}

Pregunta:
{question}
""".strip()

    push_history(session, "user", question)

    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    text = (resp.text or "").strip()

    # Si el modelo incluyó un /product/ en su texto, guárdalo también
    purl = extract_product_url(text)
    if purl:
        session["last_product_url"] = purl

    cta_lines = [f"👉 Contacto: {CTA_URL}"]
    if HUMAN_WHATSAPP_URL:
        cta_lines.append(f"💬 WhatsApp: {HUMAN_WHATSAPP_URL}")

    final = text + "\n\n" + "\n".join(cta_lines)

    push_history(session, "assistant", final)

    return {"answer": final, "sources": sources}


# ---------------------------
# API Models
# ---------------------------
class ChatIn(BaseModel):
    message: str
    session_id: str | None = None


# ---------------------------
# Routes
# ---------------------------
@app.on_event("startup")
def _startup():
    ensure_index()


@app.get("/", response_class=RedirectResponse)
def root():
    return RedirectResponse(url="/widget")


@app.get("/health")
def health():
    return {"ok": True, "site": SITE_URL}


@app.post("/api/chat")
def chat(payload: ChatIn):
    session_id, session = get_session(payload.session_id)
    result = generate_answer(payload.message, session)
    result["session_id"] = session_id
    return result


@app.post("/admin/reindex")
def reindex():
    info = build_index()
    return {"ok": True, **info}


@app.get("/widget", response_class=HTMLResponse)
def widget():
    return f"""
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{BRAND_NAME} Chat</title>
  <style>
    :root {{
      --bg: #0b1220;
      --card: rgba(255,255,255,.06);
      --border: rgba(255,255,255,.10);
      --text: rgba(255,255,255,.92);
      --muted: rgba(255,255,255,.65);
      --accent: #67bed9;
      --accent2: #1d87ea;
    }}
    html,body {{ height:100%; margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto; background: radial-gradient(1200px 700px at 30% 10%, rgba(103,190,217,.25), transparent 55%), radial-gradient(900px 600px at 80% 30%, rgba(29,135,234,.20), transparent 55%), var(--bg); color: var(--text); }}
    .wrap {{ height:100%; display:flex; align-items:center; justify-content:center; padding:14px; }}
    .card {{
      width:min(420px, 100%);
      height:min(640px, 100%);
      border:1px solid var(--border);
      background: linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.04));
      border-radius:18px;
      box-shadow: 0 18px 60px rgba(0,0,0,.55);
      overflow:hidden;
      display:flex; flex-direction:column;
    }}
    .header {{
      padding:14px 14px 12px;
      display:flex; gap:10px; align-items:center;
      border-bottom:1px solid var(--border);
      background: rgba(0,0,0,.18);
    }}
    .dot {{ width:10px; height:10px; border-radius:99px; background: #22c55e; box-shadow: 0 0 0 4px rgba(34,197,94,.12); }}
    .title {{ font-weight:700; letter-spacing:.2px; }}
    .sub {{ color: var(--muted); font-size:12px; margin-top:2px; }}
    .messages {{ flex:1; padding:14px; overflow:auto; display:flex; flex-direction:column; gap:10px; }}
    .bubble {{
      max-width:85%;
      padding:10px 12px;
      border-radius:14px;
      line-height:1.35;
      font-size:14px;
      border:1px solid rgba(255,255,255,.10);
      white-space:pre-wrap;
    }}
    .me {{ align-self:flex-end; background: rgba(103,190,217,.16); }}
    .bot {{ align-self:flex-start; background: rgba(255,255,255,.06); }}
    .hint {{
      padding:12px 14px;
      border-top:1px solid var(--border);
      display:flex; gap:8px; flex-wrap:wrap;
      background: rgba(0,0,0,.14);
    }}
    .chip {{
      border:1px solid rgba(255,255,255,.14);
      background: rgba(255,255,255,.06);
      color: var(--text);
      padding:8px 10px;
      border-radius:999px;
      cursor:pointer;
      font-size:13px;
    }}
    .composer {{
      padding:12px 14px;
      border-top:1px solid var(--border);
      display:flex; gap:10px;
      background: rgba(0,0,0,.20);
    }}
    input {{
      flex:1;
      border-radius:12px;
      border:1px solid rgba(255,255,255,.14);
      background: rgba(255,255,255,.06);
      color: var(--text);
      padding:10px 12px;
      outline:none;
    }}
    button {{
      border:none;
      border-radius:12px;
      padding:10px 12px;
      color:white;
      cursor:pointer;
      background: linear-gradient(135deg, var(--accent), var(--accent2));
      font-weight:700;
    }}
    .small {{ font-size:12px; color: var(--muted); padding: 0 14px 12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="header">
        <div class="dot"></div>
        <div>
          <div class="title">{BRAND_NAME} Assistant</div>
          <div class="sub">Respondo dudas y te guío al mejor siguiente paso ✅</div>
        </div>
      </div>

      <div id="msgs" class="messages"></div>

      <div class="hint">
        <div class="chip" onclick="quick('¿Qué servicios ofrece {BRAND_NAME}?')">Servicios</div>
        <div class="chip" onclick="quick('Quiero automatizar mi trabajo, ¿por dónde empiezo?')">Automatizar</div>
        <div class="chip" onclick="quick('¿Cómo los contacto?')">Contacto</div>
      </div>

      <div class="composer">
        <input id="inp" placeholder="Escribe tu pregunta…" />
        <button onclick="send()">Enviar</button>
      </div>
      <div class="small">Tip: pregunta como cliente real (ej: “necesito un dashboard”, “quiero IA para mi negocio”).</div>
    </div>
  </div>

<script>
const msgs = document.getElementById('msgs');
const inp = document.getElementById('inp');

// Session ID persistente
let sessionId = localStorage.getItem('dataky_session_id') || '';

function addBubble(text, who) {{
  const div = document.createElement('div');
  div.className = 'bubble ' + who;
  div.textContent = text;
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
}}

addBubble("Hola 👋 Soy el asistente de {BRAND_NAME}. ¿Qué quieres lograr hoy: vender más, ahorrar tiempo con automatización o aprender IA/datos?", "bot");

function quick(text) {{
  inp.value = text;
  send();
}}

async function send() {{
  const text = (inp.value || '').trim();
  if(!text) return;
  inp.value = '';
  addBubble(text, 'me');
  addBubble("Pensando…", "bot");
  const thinking = msgs.lastChild;

  try {{
    const res = await fetch('/api/chat', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ message: text, session_id: sessionId }})
    }});
    const data = await res.json();

    // guarda session_id la primera vez
    if (data.session_id && !sessionId) {{
      sessionId = data.session_id;
      localStorage.setItem('dataky_session_id', sessionId);
    }}

    thinking.textContent = data.answer || "No pude responder en este momento.";
  }} catch (e) {{
    thinking.textContent = "Ups… hubo un error. Intenta de nuevo.";
  }}
}}

inp.addEventListener('keydown', (e) => {{
  if(e.key === 'Enter') send();
}});
</script>
</body>
</html>
""".strip()
