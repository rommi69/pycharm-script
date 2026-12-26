import time
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="NEXUS // Next-Gen AI Platform",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# 1. GLOBAL NEXT-GEN AI STYLING (Cyber-Obsidian & Glassmorphism)
# ---------------------------------------------------------
st.markdown("""
<style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    #MainMenu, footer, header {visibility: hidden;}

    /* Futuristic Grid + Radial Glow Background */
    .stApp {
        background-color: #05070c;
        background-image:
            radial-gradient(circle at 50% 0%, rgba(99, 102, 241, 0.22) 0%, rgba(16, 185, 129, 0.06) 35%, transparent 70%),
            linear-gradient(rgba(255, 255, 255, 0.025) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.025) 1px, transparent 1px);
        background-size: 100% 100%, 42px 42px, 42px 42px;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        max-width: 1080px;
    }

    /* Top Pill Badge */
    .ai-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 16px;
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.14);
        border: 1px solid rgba(129, 140, 248, 0.4);
        color: #c7d2fe;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 0.08em;
        margin-bottom: 1.2rem;
    }
    .dot-live {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10b981;
        box-shadow: 0 0 10px #10b981;
    }

    /* Landing Page Hero */
    .landing-hero {
        text-align: center;
        padding: 2.5rem 1rem 2rem 1rem;
    }
    .landing-title {
        font-size: 3.4rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        line-height: 1.1;
        background: linear-gradient(135deg, #ffffff 15%, #a5b4fc 55%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .landing-desc {
        color: #94a3b8;
        font-size: 1.12rem;
        max-width: 640px;
        margin: 0 auto 2rem auto;
        line-height: 1.6;
    }

    /* Next-Gen Bento Feature Cards */
    .bento-card {
        background: linear-gradient(160deg, rgba(17, 23, 38, 0.85), rgba(9, 12, 20, 0.92));
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 1.6rem;
        min-height: 215px;
        transition: all 0.3s ease;
        box-shadow: 0 10px 35px rgba(0, 0, 0, 0.35);
        margin-bottom: 0.75rem;
    }
    .bento-card:hover {
        border-color: rgba(99, 102, 241, 0.6);
        box-shadow: 0 0 35px rgba(99, 102, 241, 0.2);
        transform: translateY(-3px);
    }
    .bento-icon {
        font-size: 2rem;
        margin-bottom: 0.8rem;
        display: inline-block;
        padding: 10px 14px;
        border-radius: 14px;
        background: rgba(99, 102, 241, 0.14);
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
    .bento-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.4rem;
    }
    .bento-text {
        font-size: 0.9rem;
        color: #94a3b8;
        line-height: 1.5;
    }

    /* Match Card inside Agent Page */
    .neural-card {
        background: linear-gradient(145deg, rgba(22, 29, 47, 0.9), rgba(13, 17, 28, 0.95));
        border: 1px solid rgba(99, 102, 241, 0.45);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin: 0.7rem 0 0.5rem 0;
    }
    .cat-tag {
        color: #34d399;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 2px 9px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
    }

    /* Action Buttons */
    div.stButton > button {
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. SHARED DATA & FILE INDEX
# ---------------------------------------------------------
DEFAULT_FILES = [
    {
        "title": "YouTube",
        "category": "PLATFORM",
        "description": "Global video streaming network for technical tutorials, lectures, and media.",
        "tags": "youtube video watch stream tutorials channel media",
        "url": "https://youtube.com"
    },
    {
        "title": "Python Web Scraping & Automation Blueprint",
        "category": "PDF • 2.4 MB",
        "description": "End-to-end architecture for BeautifulSoup, Requests, Playwright, anti-bot headers, and CSV pipelines.",
        "tags": "python automation scraping code script beautifulsoup playwright",
        "url": "https://python.org"
    },
    {
        "title": "University AI Integration Interview Framework",
        "category": "DOC • 12 Qs",
        "description": "Structured research questions designed for students, faculty, and university administrators.",
        "tags": "university ai interview questions students professors education pdf",
        "url": "https://example.com"
    },
    {
        "title": "IELTS Speaking Band 8+ Playbook",
        "category": "PLAYBOOK",
        "description": "High-scoring lexical resources, cue-card structures, and fluency frameworks for speaking exams.",
        "tags": "ielts speaking english playbook templates vocabulary exam",
        "url": "https://example.com"
    },
    {
        "title": "Digital Logic Design (DLD) Core Notes",
        "category": "NOTES • PDF",
        "description": "Boolean minimization, Karnaugh maps, DeMorgan's law, full adders, multiplexers, and Verilog HDL.",
        "tags": "dld digital logic design kmap boolean verilog circuits exam",
        "url": "https://example.com"
    }
]

if "file_catalog" not in st.session_state:
    st.session_state.file_catalog = DEFAULT_FILES.copy()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Neural router active. Tell me what document, study guide, or website you need, and I will route you directly to it."
        }
    ]

# ---------------------------------------------------------
# 3. PAGE 1: NEXT-GEN LANDING PAGE (HOME)
# ---------------------------------------------------------
def home_page():
    st.markdown("""
    <div class="landing-hero">
        <div class="ai-badge"><span class="dot-live"></span> NEXUS OS v3.0 • AUTONOMOUS WORKSPACE</div>
        <div class="landing-title">Next-Gen AI Tools.<br>Built for Instant Execution.</div>
        <div class="landing-desc">
            Select an intelligent module below to launch dedicated AI agents, semantic file routers, and automated Python workflows.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("""
        <div class="bento-card">
            <div class="bento-icon">🤖</div>
            <div class="bento-title">AI File & Link Agent</div>
            <div class="bento-text">Conversational semantic agent that understands natural questions and redirects you straight to exact files or platforms.</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Launch File Agent →", type="primary", use_container_width=True):
            st.switch_page(agent_page_obj)

    with col2:
        st.markdown("""
        <div class="bento-card">
            <div class="bento-icon">🕸️</div>
            <div class="bento-title">Web Data Extractor</div>
            <div class="bento-text">Automated Python scraper module to extract structured links, headings, and datasets from any live URL.</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Scraper Lab →", use_container_width=True):
            st.switch_page(scraper_page_obj)

    with col3:
        st.markdown("""
        <div class="bento-card">
            <div class="bento-icon">📚</div>
            <div class="bento-title">Knowledge Vault</div>
            <div class="bento-text">Browse the complete directory of indexed PDFs, study blueprints, and verified endpoints in one place.</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Explore Vault →", use_container_width=True):
            st.switch_page(vault_page_obj)

# ---------------------------------------------------------
# 4. PAGE 2: AI FILE FINDER & REDIRECT AGENT
# ---------------------------------------------------------
def file_agent_page():
    top_col1, top_col2 = st.columns([1, 5])
    with top_col1:
        if st.button("← Home", use_container_width=True):
            st.switch_page(home_page_obj)
    with top_col2:
        st.markdown("### 🤖 AI File Finder & Redirect Agent")

    st.caption("Ask in plain English — the agent matches your intent and generates a direct redirect route.")

    def find_best_files(query, catalog, top_n=2):
        corpus = [f"{i['title']} {i['description']} {i['tags']}" for i in catalog]
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(corpus + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        ranked = scores.argsort()[::-1]
        return [(catalog[idx], float(scores[idx])) for idx in ranked[:top_n] if scores[idx] > 0.08]

        def render_match(item, score):
            conf = min(int(score * 100) + 38, 99)
            with st.container(border=True):
                st.caption(f"**{item.get('category', 'RESOURCE')}** • `{conf}% MATCH`")
                st.markdown(f"#### {item['title']}")
                st.write(item['description'])
                st.link_button(
                    f"↗ Redirect to {item['title']}",
                    item["url"],
                    type="primary",
                    use_container_width=True
                )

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

# ---------------------------------------------------------
# 5. PAGE 3: WEB SCRAPER LAB
# ---------------------------------------------------------
def scraper_page():
    if st.button("← Home"):
        st.switch_page(home_page_obj)
    st.markdown("### 🕸️ Automated Web Data Extractor")
    st.info("Ready to connect your Python BeautifulSoup / Playwright automation script here.")

# ---------------------------------------------------------
# 6. PAGE 4: KNOWLEDGE VAULT (DIRECTORY)
# ---------------------------------------------------------
def vault_page():
    if st.button("← Home"):
        st.switch_page(home_page_obj)
    st.markdown("### 📚 Indexed Knowledge Vault")
    for item in st.session_state.file_catalog:
        with st.container(border=True):
            st.caption(f"**{item.get('category', 'LINK')}**")
            st.markdown(f"#### {item['title']}")
            st.write(item['description'])
            st.link_button(f"↗ Open {item['title']}", item["url"], use_container_width=True)

# ---------------------------------------------------------
# 7. MULTI-PAGE ROUTER
# ---------------------------------------------------------
home_page_obj = st.Page(home_page, title="Home", icon="⚡", default=True)
agent_page_obj = st.Page(file_agent_page, title="AI File Agent", icon="🤖")
scraper_page_obj = st.Page(scraper_page, title="Web Scraper", icon="🕸️")
vault_page_obj = st.Page(vault_page, title="Knowledge Vault", icon="📚")

pg = st.navigation([home_page_obj, agent_page_obj, scraper_page_obj, vault_page_obj], position="hidden")
pg.run()



