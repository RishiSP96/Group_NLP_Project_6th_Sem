"""
app.py  ── DEBUG BUILD
───────────────────────
Streamlit UI for Basket_AI with full pipeline diagnostics wired into
the interface. Every stage now surfaces its state inside collapsible
`st.expander` blocks so you can see exactly where failures occur.

DEBUG additions vs. original:
  1. LLM Output expander  — shows raw JSON string from OpenRouter
  2. URL Discovery panel  — lists every URL discovered (or "0 found" error)
  3. Scraper Results panel — per-product scrape status with selector audit
  4. Ranker Score table   — raw similarity scores in the UI (not just terminal)
  5. Pipeline is no longer cached during debug so every run is fresh
  6. headless=False toggle in sidebar
"""

import os
import time
import json
import subprocess
import streamlit as st
from dotenv import load_dotenv

from intent_parser import OpenRouterQuotaError, parse_user_intent
from scraper import discover_product_urls, scrape_products
from ranker import rank_products

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🛍️ Basket_AI – Debug Mode",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS  (identical to production build)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero {
    background: linear-gradient(135deg, #FF6B35 0%, #F7931E 50%, #FFCD3C 100%);
    border-radius: 16px; padding: 2.5rem 2rem; text-align: center;
    margin-bottom: 2rem; box-shadow: 0 8px 32px rgba(255,107,53,0.25);
}
.hero h1 { color:white; font-size:2.4rem; margin:0; font-weight:800; letter-spacing:-0.5px; }
.hero p  { color:rgba(255,255,255,0.9); font-size:1.05rem; margin:0.5rem 0 0; }
.badge-row { display:flex; flex-wrap:wrap; gap:0.5rem; margin-bottom:1.5rem; }
.badge {
    background:#fff3e0; color:#e65100; border:1px solid #ffcc80;
    border-radius:20px; padding:0.25rem 0.75rem; font-size:0.8rem; font-weight:600;
}
.badge.budget { background:#e8f5e9; color:#2e7d32; border-color:#a5d6a7; }
.product-card {
    background:#ffffff; border:1px solid #e8eaf6; border-radius:14px;
    padding:1rem; height:100%; transition:box-shadow 0.2s,transform 0.2s;
    display:flex; flex-direction:column; box-shadow:0 2px 8px rgba(0,0,0,0.06);
}
.product-card:hover { box-shadow:0 8px 24px rgba(0,0,0,0.12); transform:translateY(-3px); }
.platform-amazon  { background:#fff3e0; color:#e65100; }
.platform-flipkart{ background:#e3f2fd; color:#1565c0; }
.platform-other   { background:#f3e5f5; color:#6a1b9a; }
.platform-pill {
    display:inline-block; border-radius:20px; padding:0.15rem 0.6rem;
    font-size:0.72rem; font-weight:700; margin-bottom:0.5rem;
}
.product-title {
    font-size:0.88rem; font-weight:600; color:#212121; line-height:1.4;
    display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical;
    overflow:hidden; flex:1; margin-bottom:0.5rem;
}
.product-price { font-size:1.35rem; font-weight:800; color:#2e7d32; margin:0.4rem 0; }
.price-na { color:#9e9e9e; font-size:0.85rem; }
.relevance-bar-bg {
    background:#f5f5f5; border-radius:6px; height:5px;
    margin:0.4rem 0 0.6rem; overflow:hidden;
}
.relevance-bar-fill { height:100%; border-radius:6px; background:linear-gradient(90deg,#FF6B35,#FFCD3C); }
.buy-button {
    display:block; text-align:center;
    background:linear-gradient(90deg,#FF6B35,#F7931E);
    color:white !important; text-decoration:none !important;
    border-radius:8px; padding:0.5rem 1rem; font-size:0.82rem; font-weight:700;
    margin-top:auto; transition:opacity 0.2s;
}
.buy-button:hover { opacity:0.88; }
.section-title {
    font-size:1.2rem; font-weight:700; color:#212121; margin:1.5rem 0 1rem;
    display:flex; align-items:center; gap:0.4rem;
}
.info-box {
    background:#fff8e1; border-left:4px solid #FFC107;
    border-radius:8px; padding:1rem 1.2rem; font-size:0.9rem; color:#5d4037;
}
.debug-header {
    font-size:0.75rem; font-weight:700; letter-spacing:0.08em;
    text-transform:uppercase; color:#888; margin-bottom:0.25rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Card helpers  (unchanged from production)
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_price(price) -> str:
    if price is None:
        return '<span class="price-na">Price unavailable</span>'
    return f'<span class="product-price">₹{price:,}</span>'

def _platform_pill(platform: str) -> str:
    css = {"Amazon": "platform-amazon", "Flipkart": "platform-flipkart"}.get(platform, "platform-other")
    icon = {"Amazon": "🛒", "Flipkart": "🏪"}.get(platform, "🔗")
    return f'<span class="platform-pill {css}">{icon} {platform}</span>'

def _relevance_bar(score: float) -> str:
    pct = int(score * 100)
    return (f'<div class="relevance-bar-bg">'
            f'<div class="relevance-bar-fill" style="width:{pct}%"></div></div>'
            f'<span style="font-size:0.7rem;color:#9e9e9e;">Relevance: {pct}%</span>')

def _product_card(product: dict) -> str:
    title    = product.get("title", "Unknown Product")
    price    = product.get("price")
    url      = product.get("url", "#")
    image    = product.get("image", "")
    platform = product.get("platform", "Other")
    score    = product.get("score", 0.0)
    img_html = (
        f'<img src="{image}" style="width:100%;height:140px;object-fit:contain;'
        f'border-radius:8px;background:#f5f5f5;margin-bottom:0.6rem;" '
        f'onerror="this.style.display=\'none\'" />' if image else ""
    )
    return f"""
    <div class="product-card">
        {img_html}
        {_platform_pill(platform)}
        <div class="product-title" title="{title}">{title}</div>
        {_fmt_price(price)}
        {_relevance_bar(score)}
        <a class="buy-button" href="{url}" target="_blank" rel="noopener">View &amp; Buy →</a>
    </div>"""

def _render_intent_badges(intent: dict) -> None:
    parts = [f'<span class="badge">🏷️ {intent["product_category"]}</span>']
    for feat in intent.get("features", [])[:5]:
        parts.append(f'<span class="badge">✓ {feat}</span>')
    if intent.get("budget_inr"):
        parts.append(f'<span class="badge budget">💰 Under ₹{intent["budget_inr"]:,}</span>')
    st.markdown(f'<div class="badge-row">{"".join(parts)}</div>', unsafe_allow_html=True)

def _set_query(q: str) -> None:
    st.session_state["query_input"] = q

def _clear_query() -> None:
    st.session_state["query_input"] = ""

# ─────────────────────────────────────────────────────────────────────────────
# Dialog for quota error
# ─────────────────────────────────────────────────────────────────────────────
@st.dialog("OpenRouter Free Tier Ended")
def _show_quota_popup() -> None:
    st.warning("Your OpenRouter free-tier credits appear to be exhausted.")
    st.markdown("Update your API key or add billing on [openrouter.ai](https://openrouter.ai/).")
    st.info("After updating the key in the sidebar, click **Find Products** again.")

# ─────────────────────────────────────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🛍️ Basket_AI <span style="font-size:1rem;opacity:0.8;font-weight:400;">🐛 Debug Mode</span></h1>
    <p>Smart product discovery for Indian e-commerce — full pipeline diagnostics active</p>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    api_key_input = st.text_input(
        "OpenRouter API Key",
        value=os.getenv("OPENROUTER_API_KEY", ""),
        type="password",
        help="Get a free key at openrouter.ai",
    )
    if api_key_input:
        os.environ["OPENROUTER_API_KEY"] = api_key_input

    st.markdown("---")
    st.markdown("### 🐛 Debug Controls")

    headless = st.toggle(
        "Run browser headless",
        value=True,
        help="Turn OFF to watch the Chromium browser open (useful for spotting CAPTCHAs)",
    )
    os.environ["PLAYWRIGHT_HEADLESS"] = "true" if headless else "false"

    max_urls = st.slider(
        "Max URLs to scrape",
        min_value=2, max_value=16, value=6, step=2,
        help="Fewer = faster debug run",
    )

    show_selector_audit = st.checkbox("Show selector audit in debug panel", value=True)

    st.markdown("---")
    st.markdown("**Example queries:**")
    for ex in [
        "Durable hiking backpack under ₹2000",
        "Wireless earphones noise cancellation under ₹3000",
        "Non-stick cookware set below ₹1500",
        "Running shoes for men under ₹4000",
    ]:
        st.button(ex, use_container_width=True, on_click=_set_query, args=(ex,))

    st.markdown("---")
    st.markdown("### 📁 Debug Files")
    if st.button("Open screenshots folder"):
        subprocess.Popen(["explorer", "debug_screenshots"] if os.name == "nt" else ["open", "debug_screenshots"])
    st.caption("Screenshots: `debug_screenshots/`\nHTML dumps: `debug_html/`")

# ─────────────────────────────────────────────────────────────────────────────
# Search bar
# ─────────────────────────────────────────────────────────────────────────────
query = st.text_input(
    label="🔍 What are you looking for?",
    placeholder='e.g. "durable hiking backpack under ₹2000"',
    key="query_input",
    label_visibility="collapsed",
)

col_search, col_clear = st.columns([5, 1])
with col_search:
    search_clicked = st.button("🔍  Find Products", type="primary", use_container_width=True)
with col_clear:
    st.button("✕ Clear", use_container_width=True, on_click=_clear_query)

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline execution with per-stage debug panels
# ─────────────────────────────────────────────────────────────────────────────
if search_clicked and query.strip():

    if not os.getenv("OPENROUTER_API_KEY", "").startswith("sk-or"):
        st.error("⚠️ Enter a valid OpenRouter API key in the sidebar (starts with `sk-or-`).")
        st.stop()

    # ── STAGE 1: Intent Parsing ───────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔬 Pipeline Diagnostics")

    with st.status("🧠 Stage 1 — Parsing intent with LLM …", expanded=True) as s1:
        t0 = time.time()
        try:
            intent = parse_user_intent(query.strip())
            s1.update(label=f"✅ Stage 1 — Intent parsed ({time.time()-t0:.1f}s)", state="complete")
        except OpenRouterQuotaError:
            s1.update(label="❌ Stage 1 — OpenRouter quota exhausted", state="error")
            _show_quota_popup()
            st.stop()
        except Exception as e:
            s1.update(label=f"❌ Stage 1 — {e}", state="error")
            st.error(f"Intent parsing failed: {e}")
            st.stop()

    with st.expander("🔍 Debug: LLM Raw Output & Parsed Intent", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="debug-header">Raw LLM text</div>', unsafe_allow_html=True)
            raw_text = intent.get("_raw_llm_text", "(not captured)")
            st.code(raw_text if raw_text else "(empty — check terminal for error)", language="json")
            if intent.get("_fallback"):
                st.warning("⚠️ JSON parsing failed. A **fallback intent** is being used. "
                           "The raw LLM text above is not valid JSON — check the model output.")
        with col_b:
            st.markdown('<div class="debug-header">Parsed intent dict</div>', unsafe_allow_html=True)
            display_intent = {k: v for k, v in intent.items() if not k.startswith("_")}
            st.json(display_intent)

    # ── STAGE 2: URL Discovery ────────────────────────────────────────────
    with st.status("🌐 Stage 2 — Discovering product URLs via DuckDuckGo …", expanded=True) as s2:
        t0 = time.time()
        try:
            candidate_urls = discover_product_urls(
                search_keywords=intent["search_keywords"],
                budget_inr=intent.get("budget_inr"),
            )
            candidate_urls = candidate_urls[:max_urls]
            label = (f"✅ Stage 2 — Found {len(candidate_urls)} URLs ({time.time()-t0:.1f}s)"
                     if candidate_urls else
                     f"⚠️ Stage 2 — 0 URLs found ({time.time()-t0:.1f}s)")
            state = "complete" if candidate_urls else "error"
            s2.update(label=label, state=state)
        except Exception as e:
            s2.update(label=f"❌ Stage 2 — {e}", state="error")
            st.error(f"URL discovery failed: {e}")
            st.stop()

    with st.expander("🔍 Debug: Discovered URLs", expanded=True):
        st.markdown('<div class="debug-header">DDG search used this keyword string</div>',
                    unsafe_allow_html=True)
        st.code(intent.get("search_keywords", "(none)"))

        if not candidate_urls:
            st.error("🚨 Web search returned **0 links**. Possible causes:\n"
                     "- DuckDuckGo is rate-limiting your IP (try again in ~60 s)\n"
                     "- Keywords are too specific — try shorter `search_keywords`\n"
                     "- No network connectivity to duckduckgo.com")
        else:
            amazon_urls   = [u for u in candidate_urls if u["platform"] == "Amazon"]
            flipkart_urls = [u for u in candidate_urls if u["platform"] == "Flipkart"]
            st.success(f"Found **{len(candidate_urls)}** URLs  "
                       f"({len(amazon_urls)} Amazon, {len(flipkart_urls)} Flipkart)")

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**🛒 Amazon URLs**")
                for u in amazon_urls:
                    st.markdown(f"[{u['url'][:70]}…]({u['url']})")
            with col_b:
                st.markdown("**🏪 Flipkart URLs**")
                for u in flipkart_urls:
                    st.markdown(f"[{u['url'][:70]}…]({u['url']})")

    if not candidate_urls:
        st.stop()

    # ── STAGE 3: Playwright Scraping ──────────────────────────────────────
    mode_note = "👁️ visible browser" if not headless else "headless"
    with st.status(f"🎭 Stage 3 — Scraping {len(candidate_urls)} pages ({mode_note}) …",
                   expanded=True) as s3:
        t0 = time.time()
        try:
            raw_products = scrape_products(candidate_urls)
            ok = len(raw_products)
            s3.update(label=f"{'✅' if ok else '⚠️'} Stage 3 — "
                            f"Scraped {ok}/{len(candidate_urls)} pages ({time.time()-t0:.1f}s)",
                      state="complete" if ok else "error")
        except Exception as e:
            s3.update(label=f"❌ Stage 3 — {e}", state="error")
            st.error(f"Scraping failed: {e}")
            st.stop()

    with st.expander("🔍 Debug: Scraper Results & Selector Audit", expanded=True):
        if not raw_products:
            st.error(
                "🚨 Playwright scraped **0 products**. Check:\n"
                "1. Turn OFF headless in the sidebar — watch for a CAPTCHA page\n"
                "2. Open `debug_screenshots/` to see what the browser saw\n"
                "3. Open `debug_html/` — search for the price string in the raw HTML\n"
                "4. The site may have changed its CSS selectors — look for the price "
                "element in the HTML and add the new selector to `scraper.py`"
            )
        else:
            prices_found = sum(1 for p in raw_products if p.get("price") is not None)
            st.success(f"Scraped **{len(raw_products)}** products  |  "
                       f"**{prices_found}** with prices  |  "
                       f"**{len(raw_products) - prices_found}** missing prices")

            for i, p in enumerate(raw_products, 1):
                price_str = f"₹{p['price']:,}" if p.get("price") else "❌ Not found"
                with st.expander(
                    f"{'✅' if p.get('price') else '⚠️'}  [{p['platform']}] "
                    f"{p['title'][:60]}  →  {price_str}",
                    expanded=(p.get("price") is None),   # auto-expand failed ones
                ):
                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        st.markdown(f"**URL:** [{p['url'][:80]}]({p['url']})")
                        st.markdown(f"**Title:** {p.get('title', 'N/A')}")
                        st.markdown(f"**Price:** {price_str}")
                        st.markdown(f"**Image:** {'✓' if p.get('image') else '✗'}")

                        # Screenshot preview
                        platform_key = p["platform"].lower()
                        ss_path = f"debug_screenshots/{platform_key}_{i}.png"
                        if os.path.exists(ss_path):
                            st.image(ss_path, caption=f"Screenshot at extraction time", use_container_width=True)
                        else:
                            st.caption("No screenshot found")

                    if show_selector_audit and "_debug" in p:
                        with col_b:
                            st.markdown("**Selector Audit**")
                            audit = p["_debug"].get("selectors", {})
                            for sel, info in audit.items():
                                kind = "✅" if info["count"] > 0 and info["text"] else (
                                       "🟡" if info["count"] > 0 else "❌")
                                st.markdown(
                                    f'<small>{kind} `{sel}` → '
                                    f'{info["count"]} hits  '
                                    f'`{info["text"][:30]}`</small>',
                                    unsafe_allow_html=True,
                                )

    if not raw_products:
        st.stop()

    # ── STAGE 4: Semantic Ranking ─────────────────────────────────────────
    with st.status("🧮 Stage 4 — Ranking by semantic similarity …", expanded=True) as s4:
        t0 = time.time()
        try:
            ranked = rank_products(
                query=query.strip(),
                products=raw_products,
                budget_inr=intent.get("budget_inr"),
                top_k=15,
            )
            s4.update(label=f"✅ Stage 4 — Ranking complete ({time.time()-t0:.1f}s)",
                      state="complete")
        except Exception as e:
            s4.update(label=f"❌ Stage 4 — {e}", state="error")
            st.error(f"Ranking failed: {e}")
            st.stop()

    with st.expander("🔍 Debug: Similarity Scores", expanded=False):
        st.markdown("Raw cosine similarity scores **before** budget penalty "
                    "(scores below 0.10 suggest the model isn't matching titles well):")
        score_rows = [
            {
                "Rank": i,
                "Platform": p.get("platform", "?"),
                "Score": p.get("score", 0),
                "Price (₹)": p.get("price", "N/A"),
                "Title (first 60 chars)": p.get("title", "")[:60],
            }
            for i, p in enumerate(ranked, 1)
        ]
        st.dataframe(score_rows, use_container_width=True, hide_index=True)

        if ranked and ranked[0].get("score", 0) < 0.10:
            st.warning(
                "⚠️ Max similarity score is below 0.10. This often means:\n"
                "- Product titles are too short to embed meaningfully\n"
                "- Try the multilingual model: `paraphrase-multilingual-MiniLM-L12-v2`\n"
                "- Check that `_product_text()` in `ranker.py` is building rich text"
            )

    # ─────────────────────────────────────────────────────────────────────
    # Results display
    # ─────────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-title">🎯 Detected Intent</div>', unsafe_allow_html=True)
    _render_intent_badges(intent)

    n_price = sum(1 for p in ranked if p.get("price") is not None)
    st.markdown(
        f'<div class="section-title">🛒 {len(ranked)} products found '
        f'<span style="font-size:0.85rem;font-weight:400;color:#757575;">'
        f'({n_price} with prices)</span></div>',
        unsafe_allow_html=True,
    )

    budget = intent.get("budget_inr")
    show_only_in_budget = False
    if budget:
        show_only_in_budget = st.checkbox(
            f"Show only products within budget (≤ ₹{budget:,})", value=False
        )

    display_products = ranked
    if show_only_in_budget and budget:
        display_products = [p for p in ranked if not p.get("price") or p["price"] <= budget]
        if not display_products:
            st.info("No products found within the specified budget. "
                    "Uncheck the filter to see all results.")

    cols_per_row = 3
    for row_start in range(0, len(display_products), cols_per_row):
        row = display_products[row_start:row_start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for col, product in zip(cols, row):
            with col:
                st.markdown(_product_card(product), unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    with st.expander("🔧 Full raw product JSON"):
        st.json([{k: v for k, v in p.items() if k != "_debug"} for p in display_products])

elif search_clicked and not query.strip():
    st.warning("Please enter a search query.")

else:
    st.markdown("""
    <div style="text-align:center;padding:3rem 1rem;color:#9e9e9e;">
        <div style="font-size:4rem;">🛍️</div>
        <div style="font-size:1.1rem;margin-top:0.5rem;">
            Describe what you're looking for in plain English.<br>
            <strong style="color:#FF6B35;">Basket_AI</strong> will search Amazon &amp; Flipkart for you.
        </div>
        <div style="margin-top:1rem;font-size:0.85rem;background:#fff3e0;
                    border-radius:8px;padding:0.75rem;display:inline-block;">
            🐛 <strong>Debug mode active</strong> — screenshots saved to
            <code>debug_screenshots/</code>, HTML dumps to <code>debug_html/</code>
        </div>
    </div>""", unsafe_allow_html=True)
