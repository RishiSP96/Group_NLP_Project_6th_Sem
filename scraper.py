"""
scraper.py  ── DEBUG BUILD
───────────────────────────
Two-stage product pipeline:
  1. URL Discovery  – DuckDuckGo DDGS text search, filtered to Amazon/Flipkart
  2. Detail Extraction – Playwright headless Chromium

DEBUG additions vs. original:
  • HEADLESS toggle via env var  PLAYWRIGHT_HEADLESS=false
  • Screenshots saved as  debug_screenshots/<platform>_<n>.png  before extraction
  • Explicit selector hit-count prints for title AND price
  • Greatly expanded selector lists (covers 2023–2025 DOM changes)
  • Looser URL filtering (accepts more Amazon/Flipkart page patterns)
  • Full page HTML dump on total-failure to  debug_html/<platform>_<n>.html
  • Returns a ``_debug`` dict per product with selector audit trail
"""

import asyncio
import os
import random
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from duckduckgo_search import DDGS
from playwright.async_api import async_playwright, Page, TimeoutError as PWTimeout

# ── Debug output directories ──────────────────────────────────────────────────
_SCREENSHOT_DIR = Path("debug_screenshots")
_HTML_DIR       = Path("debug_html")
_SCREENSHOT_DIR.mkdir(exist_ok=True)
_HTML_DIR.mkdir(exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
# Set PLAYWRIGHT_HEADLESS=false in your shell to watch the browser open
_HEADLESS = os.getenv("PLAYWRIGHT_HEADLESS", "true").lower() != "false"

_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]

_MAX_DDG_RESULTS   = 8    # per platform
_PAGE_TIMEOUT_MS   = 25_000
_MAX_SCRAPE        = 16   # hard cap on URLs to visit

print(f"[Scraper] headless={_HEADLESS}  "
      f"(set PLAYWRIGHT_HEADLESS=false to watch browser)")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 – URL Discovery
# ─────────────────────────────────────────────────────────────────────────────

# Looser URL acceptance — original code was too strict
_AMAZON_ACCEPT   = re.compile(r"amazon\.in.*/(?:dp|gp/product|s\?k=)", re.I)
_FLIPKART_ACCEPT = re.compile(r"flipkart\.com.*/(?:p/|product/)", re.I)


def _is_valid_amazon_url(url: str) -> bool:
    # Accept any amazon.in URL that looks like a product (has /dp/ or similar)
    return bool(_AMAZON_ACCEPT.search(url))


def _is_valid_flipkart_url(url: str) -> bool:
    return bool(_FLIPKART_ACCEPT.search(url))


def discover_product_urls(search_keywords: str, budget_inr: Optional[int]) -> list[dict]:
    """
    Run DuckDuckGo searches for Amazon.in and Flipkart product pages.
    Returns a list of  {url, platform, snippet}  dicts.
    """
    budget_hint  = f" under ₹{budget_inr}" if budget_inr else ""
    query_base   = f"{search_keywords}{budget_hint}"

    platform_queries = [
        (f"site:amazon.in {query_base}",   "Amazon"),
        (f"site:flipkart.com {query_base}", "Flipkart"),
        # Extra broad pass without site: in case the above returns nothing
        (f"{query_base} buy online India amazon flipkart", "Any"),
    ]

    print(f"\n[Scraper] ── URL Discovery ──────────────────────────────────")
    print(f"[Scraper] Keywords: {search_keywords!r}  Budget: {budget_inr}")

    results: list[dict] = []
    seen_urls: set[str] = set()

    with DDGS() as ddgs:
        for query, label in platform_queries:
            print(f"[Scraper]   DDG query ({label}): {query!r}")
            try:
                hits = list(ddgs.text(query, max_results=_MAX_DDG_RESULTS, region="in-en"))
                print(f"[Scraper]   → {len(hits)} raw DDG hits")

                for h in hits:
                    url     = h.get("href", "")
                    snippet = h.get("body", "")
                    title   = h.get("title", "")

                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)

                    # Classify platform
                    if "amazon.in" in url:
                        if not _is_valid_amazon_url(url):
                            print(f"[Scraper]     ⛔ Rejected Amazon URL (not a product): {url[:80]}")
                            continue
                        platform = "Amazon"
                    elif "flipkart.com" in url:
                        if not _is_valid_flipkart_url(url):
                            print(f"[Scraper]     ⛔ Rejected Flipkart URL (not a product): {url[:80]}")
                            continue
                        platform = "Flipkart"
                    else:
                        # Skip unknown domains from the broad pass
                        continue

                    print(f"[Scraper]     ✓ {platform}: {url[:90]}")
                    results.append({"url": url, "platform": platform, "snippet": snippet, "title": title})

            except Exception as e:
                print(f"[Scraper]   ❌ DDG search error for {label!r}: {type(e).__name__}: {e}")
                time.sleep(2)

    print(f"[Scraper] Discovered {len(results)} valid candidate URLs")

    if not results:
        print("[Scraper] ⚠️  ZERO URLs found — check DDG connectivity or try different keywords")

    return results[:_MAX_SCRAPE]


# ─────────────────────────────────────────────────────────────────────────────
# Price / text helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_price(text: str) -> Optional[int]:
    """Extract the first plausible INR integer from a messy price string."""
    if not text:
        return None
    # Remove currency symbols and commas, then find first 2-6 digit number
    cleaned = text.replace(",", "").replace("₹", "").replace("Rs.", "").replace("Rs", "")
    m = re.search(r"\b(\d{2,6})\b", cleaned)
    return int(m.group(1)) if m else None


async def _safe_text(page: Page, selector: str) -> tuple[int, str]:
    """
    Try a CSS selector, return (count_found, inner_text).
    count_found = 0 means selector matched nothing.
    """
    try:
        els = page.locator(selector)
        count = await els.count()
        if count > 0:
            text = (await els.first.inner_text(timeout=3000)).strip()
            return count, text
        return 0, ""
    except Exception:
        return 0, ""


async def _safe_attr(page: Page, selector: str, attr: str) -> str:
    """Try a CSS selector and return an attribute value, or '' on failure."""
    try:
        el = page.locator(selector).first
        if await el.count() > 0:
            return (await el.get_attribute(attr, timeout=3000)) or ""
        return ""
    except Exception:
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# Amazon scraper
# ─────────────────────────────────────────────────────────────────────────────

# Selectors tried IN ORDER — first non-empty win is used
_AMAZON_TITLE_SELECTORS = [
    "#productTitle",
    "h1.a-size-large span",
    "h1#title span",
    "h1.product-title-word-break",
    "h1[class*='productTitle']",
    "h1",
]

_AMAZON_PRICE_SELECTORS = [
    ".a-price .a-offscreen",            # structured price (most reliable)
    "#priceblock_ourprice",
    "#priceblock_dealprice",
    "#priceblock_saleprice",
    ".a-price-whole",                   # price without paise
    "#price_inside_buybox",
    "#apex_desktop .a-price .a-offscreen",
    ".priceToPay .a-offscreen",
    ".apexPriceToPay .a-offscreen",
    "#corePrice_desktop .a-offscreen",
    ".a-color-price",                   # broad fallback
    "[data-a-color='price']",
]

_AMAZON_IMAGE_SELECTORS = [
    "#landingImage",
    "#imgTagWrapperId img",
    "#main-image",
    "#image-block img",
    ".a-dynamic-image",
]

async def _scrape_amazon(page: Page, url: str, index: int) -> Optional[dict]:
    debug_info: dict = {"url": url, "selectors": {}}

    try:
        print(f"[Scraper]   → Navigating to Amazon page …")
        await page.goto(url, wait_until="domcontentloaded", timeout=_PAGE_TIMEOUT_MS)
        await asyncio.sleep(random.uniform(1.5, 3.0))

        # Screenshot BEFORE extraction
        ss_path = str(_SCREENSHOT_DIR / f"amazon_{index}.png")
        await page.screenshot(path=ss_path, full_page=False)
        print(f"[Scraper]   📸 Screenshot saved: {ss_path}")

        # Check for CAPTCHA / robot check
        page_title = await page.title()
        print(f"[Scraper]   Page <title>: {page_title!r}")
        if any(w in page_title.lower() for w in ("robot", "captcha", "verify", "security")):
            print(f"[Scraper]   🚨 CAPTCHA / bot-check detected! Cannot scrape this page.")
            return None

        # ── Title ──────────────────────────────────────────────────────────
        title = ""
        for sel in _AMAZON_TITLE_SELECTORS:
            count, text = await _safe_text(page, sel)
            print(f"[Scraper]     Title selector {sel!r}: {count} elements, text={text[:60]!r}")
            debug_info["selectors"][f"title:{sel}"] = {"count": count, "text": text[:80]}
            if text:
                title = text
                print(f"[Scraper]   ✓ Title found via {sel!r}: {title[:80]!r}")
                break

        if not title:
            title = page_title  # last-resort fallback
            print(f"[Scraper]   ⚠️  No title selector matched — using <title>: {title[:60]!r}")

        # ── Price ──────────────────────────────────────────────────────────
        price_text = ""
        for sel in _AMAZON_PRICE_SELECTORS:
            count, text = await _safe_text(page, sel)
            print(f"[Scraper]     Price selector {sel!r}: {count} elements, text={text[:40]!r}")
            debug_info["selectors"][f"price:{sel}"] = {"count": count, "text": text[:60]}
            if text:
                price_text = text
                print(f"[Scraper]   ✓ Price text found via {sel!r}: {price_text!r}")
                break

        price = _parse_price(price_text)
        print(f"[Scraper]   Parsed price: ₹{price}")

        if price is None:
            print(f"[Scraper]   ⚠️  Price not found — saving page HTML for inspection")
            html = await page.content()
            html_path = str(_HTML_DIR / f"amazon_{index}.html")
            Path(html_path).write_text(html[:500_000], encoding="utf-8", errors="replace")
            print(f"[Scraper]   HTML saved: {html_path}")

        # ── Image ──────────────────────────────────────────────────────────
        image_url = ""
        for sel in _AMAZON_IMAGE_SELECTORS:
            src = await _safe_attr(page, sel, "src")
            if src and src.startswith("http"):
                image_url = src
                break

        return {
            "title":    title[:150],
            "price":    price,
            "url":      url,
            "image":    image_url,
            "platform": "Amazon",
            "_debug":   debug_info,
        }

    except PWTimeout:
        print(f"[Scraper]   ❌ Playwright TIMEOUT on Amazon: {url[:80]}")
        return None
    except Exception as e:
        print(f"[Scraper]   ❌ Amazon scrape error: {type(e).__name__}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Flipkart scraper
# ─────────────────────────────────────────────────────────────────────────────

_FLIPKART_TITLE_SELECTORS = [
    ".B_NuCI",
    "h1.yhB1nd",
    "h1._6EBuvT",
    "h1.VU-ZEz",
    "span.B_NuCI",
    "h1[class*='title']",
    "h1[class*='Title']",
    ".pdp-e-i-head",
    "h1",
]

_FLIPKART_PRICE_SELECTORS = [
    "._30jeq3._16Jk6d",          # sale price
    "._30jeq3",                   # any large price element
    "._16Jk6d",
    ".Nx9bqj.CxhGGd",            # newer Flipkart layout
    ".Nx9bqj",
    "._25b18.CxhGGd ._30jeq3",
    "[class*='_30jeq3']",
    ".dyC4hf [class*='_30jeq3']",
    "div[class*='price'] div",    # very broad fallback
]

_FLIPKART_IMAGE_SELECTORS = [
    "._396cs4",
    "._2r_T1I",
    ".q6DClP img",
    "img._2amPTt",
    ".CXW8mj img",
    "._2r_T1I._396cs4",
    "img[class*='image']",
]

async def _scrape_flipkart(page: Page, url: str, index: int) -> Optional[dict]:
    debug_info: dict = {"url": url, "selectors": {}}

    try:
        print(f"[Scraper]   → Navigating to Flipkart page …")
        await page.goto(url, wait_until="domcontentloaded", timeout=_PAGE_TIMEOUT_MS)
        await asyncio.sleep(random.uniform(1.5, 2.5))

        # Dismiss login popup
        for popup_sel in [
            "button._2KpZ6l._2doB4z",
            "button[class*='close']",
            "button._2KpZ6l",
            "._3GIHBu button",
        ]:
            try:
                btn = page.locator(popup_sel).first
                if await btn.count() > 0:
                    await btn.click(timeout=2000)
                    print(f"[Scraper]   ✓ Dismissed popup via {popup_sel!r}")
                    await asyncio.sleep(0.5)
                    break
            except Exception:
                pass

        # Screenshot BEFORE extraction
        ss_path = str(_SCREENSHOT_DIR / f"flipkart_{index}.png")
        await page.screenshot(path=ss_path, full_page=False)
        print(f"[Scraper]   📸 Screenshot saved: {ss_path}")

        page_title = await page.title()
        print(f"[Scraper]   Page <title>: {page_title!r}")
        if any(w in page_title.lower() for w in ("captcha", "verify", "security", "block")):
            print(f"[Scraper]   🚨 CAPTCHA / block page detected!")
            return None

        # ── Title ──────────────────────────────────────────────────────────
        title = ""
        for sel in _FLIPKART_TITLE_SELECTORS:
            count, text = await _safe_text(page, sel)
            print(f"[Scraper]     Title selector {sel!r}: {count} elements, text={text[:60]!r}")
            debug_info["selectors"][f"title:{sel}"] = {"count": count, "text": text[:80]}
            if text:
                title = text
                print(f"[Scraper]   ✓ Title found via {sel!r}: {title[:80]!r}")
                break

        if not title:
            title = page_title
            print(f"[Scraper]   ⚠️  Using <title> as fallback title: {title[:60]!r}")

        # ── Price ──────────────────────────────────────────────────────────
        price_text = ""
        for sel in _FLIPKART_PRICE_SELECTORS:
            count, text = await _safe_text(page, sel)
            print(f"[Scraper]     Price selector {sel!r}: {count} elements, text={text[:40]!r}")
            debug_info["selectors"][f"price:{sel}"] = {"count": count, "text": text[:60]}
            if text:
                price_text = text
                print(f"[Scraper]   ✓ Price text found via {sel!r}: {price_text!r}")
                break

        price = _parse_price(price_text)
        print(f"[Scraper]   Parsed price: ₹{price}")

        if price is None:
            print(f"[Scraper]   ⚠️  Price not found — saving HTML")
            html = await page.content()
            html_path = str(_HTML_DIR / f"flipkart_{index}.html")
            Path(html_path).write_text(html[:500_000], encoding="utf-8", errors="replace")
            print(f"[Scraper]   HTML saved: {html_path}")

        # ── Image ──────────────────────────────────────────────────────────
        image_url = ""
        for sel in _FLIPKART_IMAGE_SELECTORS:
            src = await _safe_attr(page, sel, "src")
            if src and src.startswith("http"):
                image_url = src
                break

        return {
            "title":    title[:150],
            "price":    price,
            "url":      url,
            "image":    image_url,
            "platform": "Flipkart",
            "_debug":   debug_info,
        }

    except PWTimeout:
        print(f"[Scraper]   ❌ Playwright TIMEOUT on Flipkart: {url[:80]}")
        return None
    except Exception as e:
        print(f"[Scraper]   ❌ Flipkart scrape error: {type(e).__name__}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Main async scrape loop
# ─────────────────────────────────────────────────────────────────────────────

async def _scrape_all(candidate_urls: list[dict]) -> list[dict]:
    products: list[dict] = []

    print(f"\n[Scraper] ── Playwright Scraping ───────────────────────────")
    print(f"[Scraper] headless={_HEADLESS}  URLs to scrape: {len(candidate_urls)}")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=_HEADLESS,
            args=[
                "--no-sandbox",
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
                "--disable-web-security",
                "--disable-features=IsolateOrigins,site-per-process",
            ],
        )
        ua = random.choice(_USER_AGENTS)
        print(f"[Scraper] User-Agent: {ua[:60]}")

        context = await browser.new_context(
            user_agent=ua,
            viewport={"width": 1366, "height": 768},
            locale="en-IN",
            timezone_id="Asia/Kolkata",
            extra_http_headers={
                "Accept-Language": "en-IN,en;q=0.9",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            },
        )
        # Spoof webdriver fingerprint
        await context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
            Object.defineProperty(navigator, 'plugins', {get: () => [1, 2, 3]});
            Object.defineProperty(navigator, 'languages', {get: () => ['en-IN', 'en']});
            window.chrome = {runtime: {}};
        """)

        page = await context.new_page()

        for i, item in enumerate(candidate_urls, 1):
            url      = item["url"]
            platform = item["platform"]
            print(f"\n[Scraper] [{i}/{len(candidate_urls)}] {platform}: {url[:90]}")

            if platform == "Amazon":
                result = await _scrape_amazon(page, url, i)
            elif platform == "Flipkart":
                result = await _scrape_flipkart(page, url, i)
            else:
                result = None

            if result:
                products.append(result)
                print(f"[Scraper]   ✅ Scraped: {result['title'][:60]!r}  price=₹{result['price']}")
            else:
                print(f"[Scraper]   ❌ No result for this URL")

            await asyncio.sleep(random.uniform(2.0, 4.0))  # polite delay

        await browser.close()

    print(f"\n[Scraper] ── Scraping complete ──")
    print(f"[Scraper] Successful: {len(products)} / {len(candidate_urls)}")
    no_price = [p for p in products if p.get("price") is None]
    print(f"[Scraper] Products with price: {len(products) - len(no_price)}")
    print(f"[Scraper] Products WITHOUT price: {len(no_price)}")

    return products


def scrape_products(candidate_urls: list[dict]) -> list[dict]:
    """Sync wrapper — safe to call from Streamlit's event-loop context."""
    if not candidate_urls:
        print("[Scraper] scrape_products() called with empty URL list — returning []")
        return []
    try:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, _scrape_all(candidate_urls))
            return future.result(timeout=300)
    except Exception as e:
        print(f"[Scraper] ❌ Fatal scraping error: {type(e).__name__}: {e}")
        return []
