import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI File Finder Agent", page_icon="🤖", layout="centered")

st.title("🤖 AI File Finder & Redirect Agent")
st.caption("Ask me what document, template, or resource you need, and I'll find the exact file and link you to it.")

# ---------------------------------------------------------
# 1. YOUR FILE CATALOG (Add your own files & links here!)
# ---------------------------------------------------------
# You can replace these sample items with your real Google Drive links,
# GitHub files, PDFs, or web resources.
DEFAULT_FILES = [
    {
        "title": "Python Web Scraping & Automation Cheat Sheet (PDF)",
        "description": "Complete guide covering BeautifulSoup, Requests, Playwright, retry logic, and proxy rotation.",
        "tags": "python automation scraping code script beautifulsoup playwright",
        "url": "https://python.org"
    },
    {
        "title": "University AI Integration Interview Questions",
        "description": "12 structured interview questions for students, professors, and administrators on AI in education.",
        "tags": "university ai interview questions students professors education pdf",
        "url": "https://example.com"
    },
    {
        "title": "IELTS Speaking Playbook & Band 8+ Templates",
        "description": "Cue card structures, high-scoring vocabulary, and fluency frameworks for IELTS speaking.",
        "tags": "ielts speaking english playbook templates vocabulary exam",
        "url": "https://example.com"
    },
    {
        "title": "Digital Logic Design (DLD) Exam Revision Notes",
        "description": "Boolean algebra, K-maps, DeMorgan's law, full adders, multiplexers, and Verilog basics.",
        "tags": "dld digital logic design kmap boolean verilog circuits exam",
        "url": "https://example.com"
    },
    {
        "title": "Digital Product Niche Selection & Launch Checklist",
        "description": "30 profitable digital book niches, pricing tiers, and step-by-step launch checklist.",
        "tags": "digital product niche ebook gumroad payhip launch checklist business",
        "url": "https://example.com"
    }
]

# Initialize session state for files and chat history
if "file_catalog" not in st.session_state:
    st.session_state.file_catalog = DEFAULT_FILES.copy()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! Tell me what file, guide, or resource you're looking for (for example: *'I need notes on Boolean algebra and K-maps'* or *'Show me the Python scraping guide'*)."
        }
    ]

# ---------------------------------------------------------
# 2. SIDEBAR: ADD NEW FILES OR UPLOAD LIVE DOCUMENTS
# ---------------------------------------------------------
with st.sidebar:
    st.header("📂 Manage File Index")
    st.write("Add new files or links to the agent's knowledge base:")

    with st.form("add_file_form", clear_on_submit=True):
        new_title = st.text_input("File Name / Title")
        new_desc = st.text_area("What is inside this file?")
        new_tags = st.text_input("Keywords (comma or space separated)")
        new_url = st.text_input("Direct File / Redirect URL", placeholder="https://google.com...")
        submitted = st.form_submit_button("Add to AI Index")

        if submitted:
            if new_title and new_url:
                st.session_state.file_catalog.append({
                    "title": new_title,
                    "description": new_desc,
                    "tags": new_tags,
                    "url": new_url
                })
                st.success(f"Added '{new_title}'!")
            else:
                st.error("Please provide at least a Title and a URL.")

    st.divider()
    st.subheader(f"Indexed Files ({len(st.session_state.file_catalog)})")
    for f in st.session_state.file_catalog:
        st.markdown(f"- [{f['title']}]({f['url']})")

# ---------------------------------------------------------
# 3. AI SEMANTIC SEARCH ENGINE (Zero-Cost NLP Matching)
# ---------------------------------------------------------
def find_best_files(user_query, catalog, top_n=2):
    corpus = [
        f"{item['title']} {item['description']} {item['tags']}"
        for item in catalog
    ]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus + [user_query])
    
    # Calculate similarity between user question and every file
    similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    ranked_indices = similarities.argsort()[::-1]

    results = []
    for idx in ranked_indices[:top_n]:
        if similarities[idx] > 0.08:  # Confidence threshold
            results.append((catalog[idx], float(similarities[idx])))
    return results

# ---------------------------------------------------------
# 4. CHAT INTERFACE (ChatGPT Style)
# ---------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "matches" in msg:
            for file_item, score in msg["matches"]:
                st.link_button(
                    label=f"↗️ Open / Redirect to: {file_item['title']}",
                    url=file_item["url"],
                    use_container_width=True
                )

if prompt := st.chat_input("Ask me to find a file..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Search for matching files
    matches = find_best_files(prompt, st.session_state.file_catalog)

    with st.chat_message("assistant"):
        if matches:
            best_file, best_score = matches[0]
            reply = (
                f"I found the exact match for your request:\n\n"
                f"**{best_file['title']}**\n"
                f"*{best_file['description']}*\n\n"
                f"Click the button below to be redirected directly to the file:"
            )
            st.markdown(reply)
            for file_item, score in matches:
                st.link_button(
                    label=f"↗️ Open / Redirect to: {file_item['title']}",
                    url=file_item["url"],
                    use_container_width=True
                )
            st.session_state.messages.append({
                "role": "assistant",
                "content": reply,
                "matches": matches
            })
        else:
            reply = (
                "I couldn't find a close match for that in my current file index. "
                "Try describing the topic differently, or check the **Indexed Files** list in the left sidebar!"
            )
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})

