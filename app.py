import time
import streamlit as st
import streamlit.components.v1 as components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Next-Gen AI Platform",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# 1. HARRY POTTER WAND CURSOR, MAGNETIC BUTTONS & GLOW CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    @import url('https://googleapis.com');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }

    /* Hide default system mouse arrow so the animated wand takes over */
    *, *::before, *::after {
        cursor: none !important;
    }

    .stApp {
        background-color: #05070c;
        background-image:
            radial-gradient(circle at 50% 0%, rgba(99, 102, 241, 0.25) 0%, rgba(16, 185, 129, 0.08) 35%, transparent 70%),
            linear-gradient(rgba(255, 255, 255, 0.025) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.025) 1px, transparent 1px);
        background-size: 100% 100%, 42px 42px, 42px 42px;
    }
    .block-container { padding-top: 1.5rem; padding-bottom: 5rem; max-width: 1080px; }

    @keyframes floatSlow {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
    }
    @keyframes floatHover {
        0%, 100% { transform: translateY(-7px) scale(1.03); }
        50% { transform: translateY(-13px) scale(1.04); }
    }
    @keyframes textGlow {
        0%, 100% { filter: drop-shadow(0 0 12px rgba(129, 140, 248, 0.35)); }
        50% { filter: drop-shadow(0 0 26px rgba(52, 211, 153, 0.65)); }
    }
    @keyframes squishBounce {
        0% { transform: scale(1, 1); }
        35% { transform: scale(1.05, 0.95); }
        65% { transform: scale(0.98, 1.02); }
        100% { transform: scale(1.01, 0.99); }
    }

    .landing-hero { text-align: center; padding: 1.5rem 1rem 1.8rem 1rem; }
    .landing-title {
        font-size: 3.5rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1.1;
        background: linear-gradient(135deg, #ffffff 15%, #a5b4fc 55%, #34d399 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
        animation: floatSlow 4.5s ease-in-out infinite, textGlow 3.5s ease-in-out infinite;
    }
    .landing-desc {
        color: #cbd5e1; font-size: 1.12rem; max-width: 640px; margin: 0 auto 2rem auto; line-height: 1.6;
    }

    /* Glass Cards with Crisp White Text */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(160deg, rgba(17, 23, 38, 0.92), rgba(9, 12, 20, 0.96)) !important;
        backdrop-filter: blur(16px);
        border: 1px solid rgba(129, 140, 248, 0.25) !important;
        border-radius: 20px !important; padding: 0.6rem;
        box-shadow: 0 10px 35px rgba(0, 0, 0, 0.45);
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"] h3 {
        color: #ffffff !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] p {
        color: #cbd5e1 !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #818cf8 !important;
        box-shadow: 0 0 38px rgba(99, 102, 241, 0.45), inset 0 0 18px rgba(52, 211, 153, 0.12);
        animation: squishBounce 0.45s ease forwards;
    }

    .float-icon {
        font-size: 2.3rem; display: inline-block; padding: 8px 14px; border-radius: 14px;
        background: rgba(99, 102, 241, 0.16); border: 1px solid rgba(129, 140, 248, 0.4);
        box-shadow: 0 0 18px rgba(99, 102, 241, 0.35);
        animation: floatSlow 3.2s ease-in-out infinite; margin-bottom: 0.5rem;
    }

    /* Floating Levitation Effect on ALL Buttons & Link Buttons */
    div.stButton > button, div.stLinkButton > a {
        border-radius: 14px !important;
        font-weight: 600 !important;
        transition: all 0.3s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }
    div.stButton > button:hover, div.stLinkButton > a:hover {
        transform: translateY(-7px) scale(1.03) !important;
        box-shadow: 0 14px 30px rgba(99, 102, 241, 0.55), 0 0 22px rgba(52, 211, 153, 0.45) !important;
        border-color: #34d399 !important;
        animation: floatHover 1.6s ease-in-out infinite !important;
    }

    /* Dark Glass Top-Left 3-Dots Menu Trigger */
    div[data-testid="stPopover"] > button {
        background: rgba(15, 20, 32, 0.9) !important;
        border: 1px solid rgba(129, 140, 248, 0.5) !important;
        border-radius: 999px !important;
        padding: 0.35rem 1rem !important;
        font-size: 1.2rem !important;
        letter-spacing: 3px !important;
        color: #c7d2fe !important;
        box-shadow: 0 0 18px rgba(99, 102, 241, 0.35) !important;
    }
    div[data-testid="stPopover"] > button:hover {
        color: #ffffff !important;
        box-shadow: 0 0 28px rgba(52, 211, 153, 0.75) !important;
    }
</style>
""", unsafe_allow_html=True)

components.html("""
<script>
const pDoc = window.parent.document;

// 1. Inject Keyframes & Animated Wand Element into Parent Page
if (!pDoc.getElementById('magic-wand-cursor')) {
    const styleEl = pDoc.createElement('style');
    styleEl.innerHTML = `
        @keyframes wandTipPulse {
            0%, 100% { filter: drop-shadow(0 0 6px #fde047) drop-shadow(0 0 14px #f59e0b); }
            50% { filter: drop-shadow(0 0 12px #ffffff) drop-shadow(0 0 24px #38bdf8); }
        }
        @keyframes sparkFade {
            0% { opacity: 1; transform: translate(-50%, -50%) scale(1) rotate(0deg); }
            100% { opacity: 0; transform: translate(var(--dx), var(--dy)) scale(0.1) rotate(180deg); }
        }
        #magic-wand-cursor {
            position: fixed;
            top: 0; left: 0;
            width: 48px; height: 48px;
            pointer-events: none;
            z-index: 999999;
            transform-origin: 40px 8px;
            transition: transform 0.08s ease-out;
            animation: wandTipPulse 1.8s infinite ease-in-out;
        }
        .wand-spark {
            position: fixed;
            pointer-events: none;
            z-index: 999998;
            font-size: 12px;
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
            <line x1="32" y1="16" x2="39" y2="9" stroke="#fde047" stroke-width="4.5" stroke-linecap="round"/>
            <circle cx="40" cy="8" r="3.5" fill="#ffffff"/>
            <path d="M40 1 L41.5 6.5 L47 8 L41.5 9.5 L40 15 L38.5 9.5 L33 8 L38.5 6.5 Z" fill="#fef08a"/>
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
            spark.style.color = Math.random() > 0.5 ? '#fde047' : '#38bdf8';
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

// 2. Synthesized Squish Sound on Hover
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
    pDoc.querySelectorAll('[data-testid="stVerticalBlockBorderWrapper"], .landing-title, button, a').forEach(el => {
        if (!el.dataset.squishBound) {
            el.dataset.squishBound = 'true';
            el.addEventListener('mouseenter', playSquish);
        }
    });
}, 800);
</script>
""", height=0, width=0)


# ---------------------------------------------------------
# 2. SHARED DATA & TOP-LEFT 3-DOT MENU BAR
# ---------------------------------------------------------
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
        <div class="landing-desc">Wave your wand over a module below to launch dedicated AI agents, semantic file routers, and automated Python workflows.</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown('<div class="float-icon">🤖</div>', unsafe_allow_html=True)
            st.markdown("### AI File & Link Agent")
            st.write("Conversational semantic agent that understands natural questions and redirects you straight to exact files or platforms.")
            if st.button("Launch File Agent →", type="primary", width="stretch"):
                st.switch_page(agent_page_obj)

    with col2:
        with st.container(border=True):
            st.markdown('<div class="float-icon">🕸️</div>', unsafe_allow_html=True)
            st.markdown("### Web Data Extractor")
            st.write("Automated Python scraper module to extract structured links, headings, and datasets from any live URL.")
            if st.button("Open Scraper Lab →", width="stretch"):
                st.switch_page(scraper_page_obj)

    with col3:
        with st.container(border=True):
            st.markdown('<div class="float-icon">📚</div>', unsafe_allow_html=True)
            st.markdown("### Knowledge Vault")
            st.write("Browse the complete directory of indexed PDFs, study blueprints, and verified endpoints in one place.")
            if st.button("Explore Vault →", width="stretch"):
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
    st.info("Ready to connect your Python BeautifulSoup / Playwright automation script here.")


def vault_page():
    render_top_menu()
    st.markdown("### 📚 Indexed Knowledge Vault")
    for item in st.session_state.file_catalog:
        cat = item.get("category", "LINK")
        with st.container(border=True):
            st.caption(cat)
            st.subheader(item["title"])
            st.write(item["description"])
            st.link_button(f"↗ Open {item['title']}", item["url"], width="stretch")


# ---------------------------------------------------------
# 4. MULTI-PAGE ROUTER
# ---------------------------------------------------------
home_page_obj = st.Page(home_page, title="Home", icon="⚡", default=True)
agent_page_obj = st.Page(file_agent_page, title="AI File Agent", icon="🤖")
scraper_page_obj = st.Page(scraper_page, title="Web Scraper", icon="🕸️")
vault_page_obj = st.Page(vault_page, title="Knowledge Vault", icon="📚")

pg = st.navigation([home_page_obj, agent_page_obj, scraper_page_obj, vault_page_obj], position="hidden")
pg.run()
