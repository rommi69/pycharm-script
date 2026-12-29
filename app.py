import time
from urllib.parse import urljoin
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Next-Gen AI Platform",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://googleapis.com');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }
    *, *::before, *::after { cursor: none !important; }

    .stApp {
        background-color: #0b0509;
        background-image:
            radial-gradient(circle at 50% 0%, rgba(244, 63, 94, 0.30) 0%, rgba(236, 72, 153, 0.14) 38%, transparent 72%),
            linear-gradient(rgba(244, 63, 94, 0.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(236, 72, 153, 0.045) 1px, transparent 1px);
        background-size: 100% 100%, 42px 42px, 42px 42px;
    }
    .block-container { padding-top: 1.5rem; padding-bottom: 5rem; max-width: 1080px; }

    @keyframes floatSlow {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
    }
    @keyframes cardFloatHover {
        0%, 100% { transform: translateY(-8px) scale(1.02); }
        50% { transform: translateY(-14px) scale(1.03); }
    }
    @keyframes textGlow {
        0%, 100% { filter: drop-shadow(0 0 14px rgba(244, 63, 94, 0.45)); }
        50% { filter: drop-shadow(0 0 28px rgba(236, 72, 153, 0.8)); }
    }
    @keyframes squishBounce {
        0% { transform: scale(1, 1); }
        35% { transform: scale(1.04, 0.95); }
        65% { transform: scale(0.98, 1.02); }
        100% { transform: translateY(-8px) scale(1.02); }
    }

    .landing-hero { text-align: center; padding: 1.4rem 1rem 2rem 1rem; }
    .landing-title {
        font-size: 3.5rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1.1;
        background: linear-gradient(135deg, #ffffff 15%, #fda4af 52%, #f472b6 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
        animation: floatSlow 4.5s ease-in-out infinite, textGlow 3.5s ease-in-out infinite;
    }
    .landing-desc {
        color: #fbcfe8; font-size: 1.12rem; max-width: 640px; margin: 0 auto 1.5rem auto; line-height: 1.6;
    }

    /* Full Clickable Neon Cards on Homepage */
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)) div.stButton > button {
        min-height: 260px !important; padding: 1.8rem 1.5rem !important; border-radius: 22px !important;
        background: linear-gradient(160deg, rgba(32, 13, 25, 0.94), rgba(14, 6, 12, 0.98)) !important;
        border: 1px solid rgba(244, 63, 94, 0.38) !important;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.55), 0 0 22px rgba(244, 63, 94, 0.14) !important;
        display: flex !important; flex-direction: column !important; align-items: flex-start !important;
        justify-content: space-between !important; text-align: left !important;
        white-space: pre-wrap !important; line-height: 1.55 !important; color: #f5d0fe !important;
        transition: all 0.3s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)) div.stButton > button p {
        font-size: 0.95rem !important; color: #f5d0fe !important; margin-bottom: 0.6rem !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)) div.stButton > button p:first-child {
        font-size: 2.4rem !important; margin-bottom: 0.8rem !important;
        filter: drop-shadow(0 0 12px rgba(244, 63, 94, 0.7));
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)) div.stButton > button strong {
        font-size: 1.3rem !important; font-weight: 700 !important; color: #ffffff !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)) div.stButton > button em {
        color: #fb7185 !important; font-style: normal !important; font-weight: 600 !important;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)) div.stButton > button:hover {
        border-color: #fb7185 !important;
        box-shadow: 0 18px 42px rgba(244, 63, 94, 0.6), 0 0 28px rgba(236, 72, 153, 0.45) !important;
        animation: squishBounce 0.45s ease forwards, cardFloatHover 2s ease-in-out 0.45s infinite !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(160deg, rgba(28, 12, 22, 0.92), rgba(13, 6, 11, 0.96)) !important;
        border: 1px solid rgba(244, 63, 94, 0.32) !important; border-radius: 18px !important;
    }
    div.stLinkButton > a {
        border-radius: 14px !important; font-weight: 600 !important;
        border: 1px solid rgba(244, 63, 94, 0.5) !important; transition: all 0.3s ease !important;
    }
    div.stLinkButton > a:hover {
        transform: translateY(-6px) scale(1.02) !important;
        box-shadow: 0 12px 28px rgba(244, 63, 94, 0.65) !important;
    }
    div[data-testid="stPopover"] > button {
        background: rgba(24, 10, 19, 0.92) !important;
        border: 1px solid rgba(244, 63, 94, 0.6) !important; border-radius: 999px !important;
        padding: 0.35rem 1rem !important; font-size: 1.2rem !important; letter-spacing: 3px !important;
        color: #fda4af !important; box-shadow: 0 0 20px rgba(244, 63, 94, 0.4) !important;
    }
    div[data-testid="stPopover"] > button:hover {
        color: #ffffff !important; box-shadow: 0 0 30px rgba(236, 72, 153, 0.85) !important;
    }
</style>
""", unsafe_allow_html=True)
components.html("""
<script>
const pDoc = window.parent.document;

if (!pDoc.getElementById('magic-wand-cursor')) {
    const styleEl = pDoc.createElement('style');
    styleEl.innerHTML = `
        @keyframes wandTipPulse {
            0%, 100% { filter: drop-shadow(0 0 6px #fb7185) drop-shadow(0 0 14px #f43f5e); }
            50% { filter: drop-shadow(0 0 12px #ffffff) drop-shadow(0 0 24px #f472b6); }
        }
        @keyframes sparkFade {
            0% { opacity: 1; transform: translate(-50%, -50%) scale(1) rotate(0deg); }
            100% { opacity: 0; transform: translate(var(--dx), var(--dy)) scale(0.1) rotate(180deg); }
        }
        #magic-wand-cursor {
            position: fixed; top: 0; left: 0; width: 48px; height: 48px;
            pointer-events: none; z-index: 999999; transform-origin: 40px 8px;
            transition: transform 0.08s ease-out;
            animation: wandTipPulse 1.8s infinite ease-in-out;
        }
        .wand-spark {
            position: fixed; pointer-events: none; z-index: 999998; font-size: 12px;
            animation: sparkFade 0.65s forwards ease-out;
        }
    `;
    pDoc.head.appendChild(styleEl);

    const wand = pDoc.createElement('div');
    wand.id = 'magic-wand-cursor';
    wand.innerHTML = `
        <svg width="48" height="48" viewBox="0 0 48 48" fill="none" xmlns="http://w3.org">
            <line x1="8" y1="40" x2="36" y2="12" stroke="#5c3a21" stroke-width="4.2" stroke-linecap="round"/>
            <line x1="8" y1="40" x2="15" y2="33" stroke="#3b2313" stroke-width="5.5" stroke-linecap="round"/>
            <line x1="32" y1="16" x2="39" y2="9" stroke="#fb7185" stroke-width="4.5" stroke-linecap="round"/>
            <circle cx="40" cy="8" r="3.5" fill="#ffffff"/>
            <path d="M40 1 L41.5 6.5 L47 8 L41.5 9.5 L40 15 L38.5 9.5 L33 8 L38.5 6.5 Z" fill="#fda4af"/>
        </svg>
    `;
    pDoc.body.appendChild(wand);

    let lastX = 0, lastSpark = 0;
    pDoc.addEventListener('mousemove', (e) => {
        const tilt = Math.max(-22, Math.min(22, (e.clientX - lastX) * 1.4));
        lastX = e.clientX;
        wand.style.left = (e.clientX - 40) + 'px';
        wand.style.top = (e.clientY - 8) + 'px';
        wand.style.transform = `rotate(${tilt}deg)`;

        const now = Date.now();
        if (now - lastSpark > 45) {
            lastSpark = now;
            const spark = pDoc.createElement('div');
            spark.className = 'wand-spark';
            spark.textContent = Math.random() > 0.4 ? '✦' : '•';
            spark.style.color = Math.random() > 0.5 ? '#fb7185' : '#f472b6';
            spark.style.left = e.clientX + 'px';
            spark.style.top = e.clientY + 'px';
            spark.style.setProperty('--dx', (Math.random() * 36 - 18) + 'px');
            spark.style.setProperty('--dy', (Math.random() * 36 + 8) + 'px');
            pDoc.body.appendChild(spark);
            setTimeout(() => spark.remove(), 650);
        }
    });

    pDoc.addEventListener('mousedown', () => {
        wand.style.transform = 'rotate(-28deg) scale(1.15)';
    });
}

let audioCtx = null;
function playSquish() {
    try {
        if (!audioCtx) audioCtx = new (window.parent.AudioContext || window.parent.webkitAudioContext)();
        if (audioCtx.state === 'suspended') audioCtx.resume();
        const now = audioCtx.currentTime;
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(220, now);
        osc.frequency.exponentialRampToValueAtTime(580, now + 0.08);
        osc.frequency.exponentialRampToValueAtTime(310, now + 0.16);
        gain.gain.setValueAtTime(0.001, now);
        gain.gain.exponentialRampToValueAtTime(0.14, now + 0.04);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.17);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now);
        osc.stop(now + 0.18);
    } catch (e) {}
}

setInterval(() => {
    pDoc.querySelectorAll('.landing-title, button, a').forEach(el => {
        if (!el.dataset.squishBound) {
            el.dataset.squishBound = 'true';
            el.addEventListener('mouseenter', playSquish);
        }
    });
}, 800);
</script>
""", height=0, width=0)

DEFAULT_FILES = [
    {"title": "YouTube", "category": "PLATFORM", "description": "Global video streaming network for tutorials, lectures, and media.", "tags": "youtube video watch stream tutorials channel media", "url": "https://youtube.com"},
    {"title": "Python Web Scraping & Automation Blueprint", "category": "PDF • 2.4 MB", "description": "Architecture for BeautifulSoup, Requests, Playwright, and CSV pipelines.", "tags": "python automation scraping code script beautifulsoup playwright", "url": "https://python.org"},
    {"title": "University AI Integration Interview Framework", "category": "DOC • 12 Qs", "description": "Structured research questions for students, faculty, and administrators.", "tags": "university ai interview questions students professors education pdf", "url": "https://example.com"},
    {"title": "IELTS Speaking Band 8+ Playbook", "category": "PLAYBOOK", "description": "High-scoring lexical resources, cue-card structures, and fluency drills.", "tags": "ielts speaking english playbook templates vocabulary exam", "url": "https://example.com"},
    {"title": "Digital Logic Design (DLD) Core Notes", "category": "NOTES • PDF", "description": "Boolean minimization, Karnaugh maps, multiplexers, and Verilog HDL.", "tags": "dld digital logic design kmap boolean verilog circuits exam", "url": "https://example.com"}
]

if "file_catalog" not in st.session_state:
    st.session_state.file_catalog = DEFAULT_FILES.copy()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Neural router active. Tell me what document, study guide, or website you need, and I will route you directly to it."}]

def render_top_menu():
    nav_col, _ = st.columns([1.5, 8.5])
    with nav_col:
        with st.popover("•••"):
            st.caption("✦ NAVIGATION")
            if st.button("⚡ Home Hub", width="stretch"):
                st.switch_page(home_page_obj)
            if st.button("🤖 AI File Agent", width="stretch"):
                st.switch_page(agent_page_obj)
            if st.button("🕸️ Web Scraper", width="stretch"):
                st.switch_page(scraper_page_obj)
            if st.button("📚 Knowledge Vault", width="stretch"):
                st.switch_page(vault_page_obj)
def home_page():
    render_top_menu()
    st.markdown("""
    <div class="landing-hero">
        <div class="landing-title">Next-Gen AI Tools.<br>Built for Instant Execution.</div>
        <div class="landing-desc">Click any glowing card below to launch dedicated AI agents, live web extractors, and indexed resource vaults.</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        if st.button(
            "🤖\n\n**AI File & Link Agent**\n\nConversational semantic agent that understands natural questions and redirects you straight to exact files or platforms.\n\n*Launch File Agent →*",
            key="card_agent",
            width="stretch"
        ):
            st.switch_page(agent_page_obj)

    with col2:
        if st.button(
            "🕸️\n\n**Web Data Extractor**\n\nAutomated Python scraper module to extract structured links, headings, and datasets from any live URL.\n\n*Open Scraper Lab →*",
            key="card_scraper",
            width="stretch"
        ):
            st.switch_page(scraper_page_obj)

    with col3:
        if st.button(
            "📚\n\n**Knowledge Vault**\n\nBrowse, search, and manage the complete directory of indexed PDFs, study blueprints, and verified endpoints.\n\n*Explore Vault →*",
            key="card_vault",
            width="stretch"
        ):
            st.switch_page(vault_page_obj)


def file_agent_page():
    render_top_menu()
    st.markdown("### 🤖 AI File Finder & Redirect Agent")
    st.caption("Ask in plain English — the agent matches your intent and generates a floating redirect button.")

    def find_best_files(query, catalog, top_n=2):
        corpus = [f"{i['title']} {i['description']} {i['tags']}" for i in catalog]
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(corpus + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        ranked = scores.argsort()[::-1]
        return [(catalog[idx], float(scores[idx])) for idx in ranked[:top_n] if scores[idx] > 0.08]

    def render_match(item, score):
        conf = min(int(score * 100) + 38, 99)
        cat = item.get("category", "RESOURCE")
        with st.container(border=True):
            st.caption(f"{cat} • {conf}% MATCH")
            st.subheader(item["title"])
            st.write(item["description"])
            st.link_button(f"↗ Redirect to {item['title']}", item["url"], type="primary", width="stretch")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="✦" if msg["role"] == "assistant" else "◉"):
            st.markdown(msg["content"])
            if "matches" in msg:
                for item, sc in msg["matches"]:
                    render_match(item, sc)

    if prompt := st.chat_input("Ask me to find a file or redirect to a site (e.g., 'Open YouTube')..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="◉"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="✦"):
            with st.status("Scanning semantic index...", expanded=False) as status:
                time.sleep(0.3)
                matches = find_best_files(prompt, st.session_state.file_catalog)
                status.update(label="Route resolved" if matches else "No match found", state="complete")

            if matches:
                reply = "Here is the exact resource matching your query:"
                st.markdown(reply)
                for item, sc in matches:
                    render_match(item, sc)
                st.session_state.messages.append({"role": "assistant", "content": reply, "matches": matches})
            else:
                reply = "I couldn't find a match for that yet. Try different keywords or check the Knowledge Vault."
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
def scraper_page():
    render_top_menu()
    st.markdown("### 🕸️ Automated Web Data Extractor")
    st.caption("Paste any live webpage URL to automatically extract all links and headings into downloadable CSV files.")

    url = st.text_input("Target Website URL:", placeholder="https://example.com")
    if st.button("⚡ Run Automated Scraper", type="primary"):
        if not url.startswith(("http://", "https://")):
            st.error("Please enter a valid URL starting with http:// or https://")
        else:
            with st.spinner("Extracting links & headings..."):
                try:
                    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
                    resp.raise_for_status()
                    soup = BeautifulSoup(resp.text, "html.parser")

                    links = [
                        {"Anchor Text": a.get_text(strip=True) or "[No Text]", "URL": urljoin(url, a["href"])}
                        for a in soup.find_all("a", href=True)
                    ]
                    df_links = pd.DataFrame(links).drop_duplicates()

                    headings = [
                        {"Tag": h.name.upper(), "Text": h.get_text(strip=True)}
                        for h in soup.find_all(["h1", "h2", "h3"])
                        if h.get_text(strip=True)
                    ]
                    df_headings = pd.DataFrame(headings)

                    st.success(f"Extracted {len(df_links)} unique links and {len(df_headings)} headings!")
                    tab1, tab2 = st.tabs(["Extracted Links", "Extracted Headings"])
                    with tab1:
                        st.dataframe(df_links, width="stretch")
                        st.download_button("⬇ Download Links CSV", df_links.to_csv(index=False).encode("utf-8"), "links.csv", "text/csv")
                    with tab2:
                        st.dataframe(df_headings, width="stretch")
                        st.download_button("⬇ Download Headings CSV", df_headings.to_csv(index=False).encode("utf-8"), "headings.csv", "text/csv")
                except Exception as e:
                    st.error(f"Scraping failed: {e}")


def vault_page():
    render_top_menu()
    st.markdown("### 📚 Indexed Knowledge Vault")
    st.caption("Search through all indexed files and resources or add new ones to your active session.")

    search_filter = st.text_input("🔍 Filter vault resources:", placeholder="Type keyword (e.g. Python, YouTube, DLD)...")

    with st.expander("➕ Add New Resource to Vault"):
        with st.form("vault_add_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                t = st.text_input("Title")
                cat = st.text_input("Category Badge", value="RESOURCE")
            with c2:
                u = st.text_input("Direct URL", placeholder="https://...")
                k = st.text_input("Keywords")
            d = st.text_input("Short Description")
            if st.form_submit_button("Save to Vault", type="primary"):
                if t and u:
                    st.session_state.file_catalog.append({"title": t, "category": cat, "description": d, "tags": k, "url": u})
                    st.rerun()

    for item in st.session_state.file_catalog:
        combined = f"{item['title']} {item['description']} {item['tags']}".lower()
        if not search_filter or search_filter.lower() in combined:
            cat = item.get("category", "LINK")
            with st.container(border=True):
                st.caption(cat)
                st.subheader(item["title"])
                st.write(item["description"])
                st.link_button(f"↗ Open {item['title']}", item["url"], width="stretch")


home_page_obj = st.Page(home_page, title="Home", icon="⚡", default=True)
agent_page_obj = st.Page(file_agent_page, title="AI File Agent", icon="🤖")
scraper_page_obj = st.Page(scraper_page, title="Web Scraper", icon="🕸️")
vault_page_obj = st.Page(vault_page, title="Knowledge Vault", icon="📚")

pg = st.navigation([home_page_obj, agent_page_obj, scraper_page_obj, vault_page_obj], position="hidden")
pg.run()

