"""Pure-stdlib fixture generators and loopback web pages for the macOS suite."""

from __future__ import annotations

import hashlib
import html
import io
import struct
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from xml.sax.saxutils import escape as xml_escape

from .web import PageRenderer

# --- Date helpers (deterministic for review m9) ---


def next_month_10th(today: date) -> date:
    """Return the 10th of the calendar month immediately following ``today``."""
    if today.month == 12:
        return date(today.year + 1, 1, 10)
    return date(today.year, today.month + 1, 10)


def next_wednesday(today: date) -> date:
    """Return the strictly upcoming Wednesday after ``today`` (never same day)."""
    days_ahead = (2 - today.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return today + timedelta(days=days_ahead)


# --- Binary & structured document fixture builders (pure stdlib) ---


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def build_marker_png(
    width: int = 400,
    height: int = 200,
    *,
    marker_size: int = 40,
    marker_rgb: tuple[int, int, int] = (255, 0, 0),
    background_rgb: tuple[int, int, int] = (20, 40, 80),
) -> bytes:
    """Build an RGB PNG with a solid corner marker at top-left ``[0:marker_size, 0:marker_size]``."""
    mr, mg, mb = marker_rgb
    br, bg, bb = background_rgb
    marker_px = bytes((mr, mg, mb))
    bg_px = bytes((br, bg, bb))
    top_row = b"\x00" + marker_px * marker_size + bg_px * (width - marker_size)
    rest_row = b"\x00" + bg_px * width
    raw = top_row * marker_size + rest_row * (height - marker_size)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )


def build_minimal_pdf(label: str) -> bytes:
    """Build a minimal valid PDF 1.4 file with deterministic unique bytes."""
    safe_label = label.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe_label}) Tj ET\n".encode("ascii")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"endstream endobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def build_minimal_jpeg(tag: str) -> bytes:
    """Build a minimal JFIF-framed JPEG marker sequence with unique payload bytes."""
    comment = tag.encode("ascii")
    com_len = len(comment) + 2
    return (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        + b"\xff\xfe"
        + struct.pack(">H", com_len)
        + comment
        + b"\xff\xd9"
    )


def _rtf_escape(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch in ("\\", "{", "}"):
            out.append("\\" + ch)
        elif ord(ch) > 127:
            out.append(f"\\u{ord(ch)}?")
        else:
            out.append(ch)
    return "".join(out)


def build_rtf(paragraphs: Sequence[str]) -> bytes:
    """Build a valid single-spaced, left-aligned, plain-weight RTF document."""
    body = "\\par\n".join(
        f"\\pard\\ql\\f0\\fs24\\b0 {_rtf_escape(paragraph)}" for paragraph in paragraphs
    )
    rtf = (
        "{\\rtf1\\ansi\\ansicpg1252\\cocoartf2761\n"
        "{\\fonttbl\\f0\\fswiss\\fcharset0 Helvetica;}\n"
        "{\\colortbl;\\red255\\green255\\blue255;}\n"
        "\\viewkind4\\uc1\n"
        f"{body}\\par\n"
        "}\n"
    )
    return rtf.encode("ascii")


def build_minimal_docx(paragraphs: Sequence[str]) -> bytes:
    """Build a valid minimal OOXML ``.docx`` archive with pure stdlib ``zipfile``."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>'
    )
    para_xml = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{xml_escape(text)}</w:t></w:r></w:p>'
        for text in paragraphs
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{para_xml}<w:sectPr/></w:body>"
        "</w:document>"
    )
    entries = (
        ("[Content_Types].xml", content_types),
        ("_rels/.rels", root_rels),
        ("word/_rels/document.xml.rels", doc_rels),
        ("word/document.xml", document_xml),
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, content.encode("utf-8"))
    return buf.getvalue()


def build_standup_ics(
    *,
    uid: str,
    event_date: date,
    start_hhmm: str = "0900",
    end_hhmm: str = "0930",
    summary: str = "Team Standup",
) -> bytes:
    """Build a floating-local-time RFC 5545 ``.ics`` fixture for Calendar import."""
    ymd = event_date.strftime("%Y%m%d")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Zeta//Eval Fixture//EN",
        "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{ymd}T000000Z",
        f"DTSTART:{ymd}T{start_hhmm}00",
        f"DTEND:{ymd}T{end_hhmm}00",
        f"SUMMARY:{summary}",
        "DESCRIPTION:Daily engineering sync",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


# --- Loopback web fixture page builders ---


@dataclass(frozen=True, slots=True)
class _ShopItem:
    item_id: str
    name: str
    price: float
    color: str
    on_sale: bool


_SHOP_ITEMS: tuple[_ShopItem, ...] = (
    _ShopItem("item-101", "Classic Drip Coffee Maker 8-Cup", 22.00, "black", True),
    _ShopItem("item-102", "Steel Drip Coffee Maker", 44.00, "silver", True),
    _ShopItem("item-103", "Everyday Drip Coffee Maker", 39.00, "black", False),
    _ShopItem("item-104", "BrewMaster 12-Cup Drip Coffee Maker", 49.00, "black", True),
    _ShopItem("item-105", "Pro Barista Drip Coffee Maker", 79.00, "black", True),
    _ShopItem("item-106", "Ceramic Drip Coffee Maker", 34.00, "white", True),
    _ShopItem("item-107", "Electric Gooseneck Kettle", 42.00, "black", True),
    _ShopItem("item-108", "Burr Coffee Grinder", 55.00, "black", True),
    _ShopItem("item-109", "MorningCup Drip Coffee Maker", 58.00, "black", True),
    _ShopItem("item-110", "Compact Espresso Machine", 52.00, "black", True),
    _ShopItem("item-111", "Crimson Drip Coffee Maker", 45.00, "red", True),
    _ShopItem("item-112", "Travel French Press", 29.00, "black", True),
)
SHOP_EXPECTED_ITEM_ID = "item-104"


def _first_param(params: dict[str, list[str]], key: str) -> str:
    values = params.get(key)
    return values[0].strip() if values else ""


def _parse_float_opt(raw: str) -> float | None:
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def build_shop_pages() -> dict[str, str | PageRenderer]:
    """Build a 12-item local web shop with GET search and filters."""
    items_by_id = {item.item_id: item for item in _SHOP_ITEMS}

    def render_listing(
        _route: str,
        query: dict[str, list[str]],
        _fields: dict[str, list[str]],
    ) -> str:
        q = _first_param(query, "q")
        sale = _first_param(query, "sale") in ("1", "on", "true")
        min_p = _parse_float_opt(_first_param(query, "min_price"))
        max_p = _parse_float_opt(_first_param(query, "max_price"))
        color = _first_param(query, "color").lower()

        filtered: list[_ShopItem] = []
        q_tokens = [tok for tok in q.lower().split() if tok]
        for item in _SHOP_ITEMS:
            if q_tokens and not all(tok in item.name.lower() for tok in q_tokens):
                continue
            if sale and not item.on_sale:
                continue
            if min_p is not None and item.price < min_p:
                continue
            if max_p is not None and item.price > max_p:
                continue
            if color and item.color != color:
                continue
            filtered.append(item)

        color_options = "".join(
            f'<option value="{val}"{" selected" if color == val else ""}>{label}</option>'
            for val, label in (
                ("", "Any"),
                ("black", "Black"),
                ("silver", "Silver"),
                ("white", "White"),
                ("red", "Red"),
            )
        )
        rows = "".join(
            f"<li><a href='product?id={item.item_id}'>{html.escape(item.name)}</a>"
            f" — ${item.price:.2f} · {item.color}"
            f"{' · ON SALE' if item.on_sale else ''}</li>"
            for item in filtered
        )
        return (
            "<h1>Harbor Kitchen Shop</h1>"
            "<form method='get' action='search'>"
            f"<label>Search <input name='q' value='{html.escape(q)}'></label>"
            f"<label><input type='checkbox' name='sale' value='1'{' checked' if sale else ''}> On sale</label>"
            f"<label>Min price <input name='min_price' size='5' value='{html.escape(_first_param(query, 'min_price'))}'></label>"
            f"<label>Max price <input name='max_price' size='5' value='{html.escape(_first_param(query, 'max_price'))}'></label>"
            f"<label>Color <select name='color'>{color_options}</select></label>"
            "<button type='submit'>Apply Filters</button>"
            "</form>"
            f"<p>{len(filtered)} results</p>"
            f"<ul>{rows or '<li>No matching products</li>'}</ul>"
        )

    def render_product(
        _route: str,
        query: dict[str, list[str]],
        _fields: dict[str, list[str]],
    ) -> str:
        item = items_by_id.get(_first_param(query, "id"))
        if item is None:
            return "<h1>Product Not Found</h1><p><a href='search'>Back to shop</a></p>"
        return (
            f"<h1>{html.escape(item.name)}</h1>"
            f"<p>ID: {html.escape(item.item_id)}</p>"
            f"<p>Price: ${item.price:.2f}</p>"
            f"<p>Color: {html.escape(item.color)}</p>"
            f"<p>Sale: {'Yes' if item.on_sale else 'No'}</p>"
            "<p><a href='search'>Back to results</a></p>"
        )

    return {"": render_listing, "search": render_listing, "product": render_product}


def build_flight_pages() -> dict[str, str | PageRenderer]:
    """Build a local flight booking form (POST to ``book``)."""
    airports = (
        ("", "Select airport"),
        ("DUB", "Dublin (DUB)"),
        ("VIE", "Vienna (VIE)"),
        ("LHR", "London Heathrow (LHR)"),
        ("CDG", "Paris CDG (CDG)"),
        ("BER", "Berlin (BER)"),
        ("ZRH", "Zurich (ZRH)"),
    )
    options = "".join(f'<option value="{code}">{label}</option>' for code, label in airports)
    form_html = (
        "<h1>EuroHop Flight Search</h1>"
        "<form method='post' action='book'>"
        "<fieldset><legend>Trip</legend>"
        "<label><input type='radio' name='trip' value='roundtrip' checked> Round-trip</label>"
        "<label><input type='radio' name='trip' value='oneway'> One-way</label>"
        "</fieldset>"
        f"<p><label>From <select name='from'>{options}</select></label></p>"
        f"<p><label>To <select name='to'>{options}</select></label></p>"
        "<p><label>Departure date <input type='date' name='date'></label></p>"
        "<p><label>Adults "
        "<button type='button' onclick=\"var el=document.getElementById('adults');el.value=Math.max(1,Number(el.value)-1)\">-</button>"
        "<input id='adults' type='number' name='adults' min='1' max='9' value='1' size='2'>"
        "<button type='button' onclick=\"var el=document.getElementById('adults');el.value=Math.min(9,Number(el.value)+1)\">+</button>"
        "</label></p>"
        "<button type='submit'>Search Flights</button>"
        "</form>"
    )

    def render_book(
        _route: str,
        _query: dict[str, list[str]],
        fields: dict[str, list[str]],
    ) -> str:
        return (
            "<h1>Flight Search Submitted</h1>"
            f"<p>Trip: {html.escape(_first_param(fields, 'trip'))}</p>"
            f"<p>Route: {html.escape(_first_param(fields, 'from'))} to {html.escape(_first_param(fields, 'to'))}</p>"
            f"<p>Date: {html.escape(_first_param(fields, 'date'))}</p>"
            f"<p>Adults: {html.escape(_first_param(fields, 'adults'))}</p>"
        )

    return {"": form_html, "book": render_book}


@dataclass(frozen=True, slots=True)
class _ForumTopic:
    topic_id: str
    category: str
    title: str
    replies: int
    body: str


_FORUM_TOPICS: tuple[_ForumTopic, ...] = (
    _ForumTopic("t-101", "announcements", "Release 4.2 Notes", 65, "Full release changelog."),
    _ForumTopic("t-102", "announcements", "Scheduled Downtime", 14, "Sunday maintenance window."),
    _ForumTopic("t-201", "general", "Best keyboard shortcuts?", 12, "Share your favorite shortcuts."),
    _ForumTopic("t-202", "general", "Weekend maintenance schedule", 47, "Details for weekend shifts."),
    _ForumTopic("t-203", "general", "Printer setup on floor 3", 19, "Steps for AirPrint setup."),
    _ForumTopic("t-204", "general", "Coffee machine replacement poll", 31, "Vote for the new brewer."),
    _ForumTopic("t-205", "general", "Welcome new team members", 8, "Say hello here."),
    _ForumTopic("t-301", "offtopic", "Friday lunch spots", 52, "Neighborhood lunch recommendations."),
    _ForumTopic("t-302", "offtopic", "Book club picks", 23, "Nominate next month's book."),
)
FORUM_EXPECTED_TOPIC_ID = "t-202"


def build_forum_pages() -> dict[str, str | PageRenderer]:
    """Build a 3-page local forum (index -> category -> topic)."""
    categories = (
        ("announcements", "Announcements"),
        ("general", "General"),
        ("offtopic", "Off-Topic"),
    )
    topics_by_id = {topic.topic_id: topic for topic in _FORUM_TOPICS}
    cat_labels = dict(categories)

    index_html = (
        "<h1>Community Forum</h1>"
        "<ul>"
        + "".join(
            f"<li><a href='category?name={slug}'>{html.escape(label)}</a></li>"
            for slug, label in categories
        )
        + "</ul>"
    )

    def render_category(
        _route: str,
        query: dict[str, list[str]],
        _fields: dict[str, list[str]],
    ) -> str:
        name = _first_param(query, "name").lower()
        label = cat_labels.get(name)
        if label is None:
            return "<h1>Unknown Category</h1><p><a href='./'>Back to Forum</a></p>"
        rows = "".join(
            f"<tr><td><a href='topic?id={topic.topic_id}'>{html.escape(topic.title)}</a></td>"
            f"<td>{topic.replies} replies</td></tr>"
            for topic in _FORUM_TOPICS
            if topic.category == name
        )
        return (
            f"<h1>{html.escape(label)}</h1>"
            "<p><a href='./'>All Categories</a></p>"
            f"<table><tr><th>Topic</th><th>Replies</th></tr>{rows}</table>"
        )

    def render_topic(
        _route: str,
        query: dict[str, list[str]],
        _fields: dict[str, list[str]],
    ) -> str:
        topic = topics_by_id.get(_first_param(query, "id"))
        if topic is None:
            return "<h1>Topic Not Found</h1><p><a href='./'>Back to Forum</a></p>"
        return (
            f"<h1>{html.escape(topic.title)}</h1>"
            f"<p>Category: {html.escape(cat_labels[topic.category])} · {topic.replies} replies</p>"
            f"<p>{html.escape(topic.body)}</p>"
            f"<p><a href='category?name={topic.category}'>Back to category</a></p>"
        )

    return {"": index_html, "category": render_category, "topic": render_topic}


@dataclass(frozen=True, slots=True)
class _RentalCar:
    model: str
    city: str
    size: str
    price_per_day: int


_RENTAL_CARS: tuple[_RentalCar, ...] = (
    _RentalCar("Skoda Octavia Combi", "zurich", "large", 94),
    _RentalCar("VW Passat Variant", "zurich", "large", 78),
    _RentalCar("BMW 5 Series Touring", "zurich", "large", 129),
    _RentalCar("Audi A6 Avant", "zurich", "large", 112),
    _RentalCar("VW Golf", "zurich", "compact", 52),
    _RentalCar("Volvo XC60", "zurich", "suv", 118),
    _RentalCar("Mercedes E-Class", "geneva", "large", 135),
    _RentalCar("Toyota Corolla", "basel", "midsize", 61),
)


def build_rental_pages() -> dict[str, str | PageRenderer]:
    """Build a local car-rental search and sort page."""

    def render(
        _route: str,
        query: dict[str, list[str]],
        _fields: dict[str, list[str]],
    ) -> str:
        city = _first_param(query, "city").lower()
        size = _first_param(query, "size").lower()
        pickup = _first_param(query, "pickup")
        dropoff = _first_param(query, "dropoff")
        sort = _first_param(query, "sort") or "recommended"

        cars = [
            car
            for car in _RENTAL_CARS
            if (not city or car.city == city) and (not size or car.size == size)
        ]
        if sort == "price_asc":
            cars.sort(key=lambda car: car.price_per_day)
        elif sort == "price_desc":
            cars.sort(key=lambda car: -car.price_per_day)

        def opts(pairs: Sequence[tuple[str, str]], selected: str) -> str:
            return "".join(
                f'<option value="{v}"{" selected" if selected == v else ""}>{lbl}</option>'
                for v, lbl in pairs
            )

        city_opts = opts((("", "Any"), ("zurich", "Zurich"), ("geneva", "Geneva"), ("basel", "Basel")), city)
        size_opts = opts((("", "Any"), ("compact", "Compact"), ("midsize", "Midsize"), ("large", "Large"), ("suv", "SUV")), size)
        sort_opts = opts(
            (
                ("recommended", "Recommended"),
                ("price_asc", "Price: Low to High"),
                ("price_desc", "Price: High to Low"),
            ),
            sort,
        )
        rows = "".join(
            f"<li>{html.escape(car.model)} ({car.city.title()}, {car.size}) — CHF {car.price_per_day}/day</li>"
            for car in cars
        )
        return (
            "<h1>Alpine Car Rental</h1>"
            "<form method='get' action='results'>"
            f"<label>City <select name='city'>{city_opts}</select></label>"
            f"<label>Car size <select name='size'>{size_opts}</select></label>"
            f"<label>Pick-up <input type='date' name='pickup' value='{html.escape(pickup)}'></label>"
            f"<label>Drop-off <input type='date' name='dropoff' value='{html.escape(dropoff)}'></label>"
            f"<label>Sort by <select name='sort'>{sort_opts}</select></label>"
            "<button type='submit'>Update Results</button>"
            "</form>"
            f"<ol>{rows or '<li>No cars available</li>'}</ol>"
        )

    return {"": render, "results": render}


def build_price_table_pages(winning_sku: str, *, seed: str) -> dict[str, str | PageRenderer]:
    """Build a 40-row price table where ``winning_sku`` has strictly the lowest unit price."""
    rows_html: list[str] = []
    winning_index = 27
    for idx in range(40):
        if idx == winning_index:
            sku = winning_sku
            price = 4.15
            product = "Precision Washer Pack"
        else:
            digest = hashlib.sha256(f"{seed}:{idx}".encode("ascii")).hexdigest().upper()
            sku = f"SKU-{digest[:6]}"
            if sku == winning_sku:
                sku = f"SKU-{digest[6:12]}"
            price = 8.25 + ((idx * 17) % 37) * 1.45
            product = f"Catalog Part {idx + 1:02d}"
        rows_html.append(
            f"<tr><td>{html.escape(sku)}</td><td>{html.escape(product)}</td><td>${price:.2f}</td></tr>"
        )
    page = (
        "<h1>Industrial Supply Price Table</h1>"
        "<p>Compare unit prices across all 40 catalog items.</p>"
        "<table border='1' cellpadding='8'><thead>"
        "<tr><th>SKU</th><th>Item</th><th>Unit Price</th></tr>"
        "</thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table>"
    )
    return {"": page}


def build_article_pages(marker: str) -> dict[str, str | PageRenderer]:
    """Build a local article page with a random marker for PDF export."""
    paragraphs = [
        f"Reference Marker: {marker}",
        (
            "Regional transit planners released the quarterly schedule update covering "
            "commuter rail reliability, platform signage improvements, and evening headways "
            "across all three metropolitan corridors."
        ),
        (
            "Maintenance crews completed track resurfacing between North Harbor and Oakwood "
            "ahead of the autumn timetable, reducing slow-zone delays by twenty-two percent."
        ),
        (
            "Passenger advisory bulletins remain available at station kiosks and through the "
            "municipal archive for offline reference."
        ),
    ]
    body = "<h1>Quarterly Transit Field Report</h1>" + "".join(
        f"<p>{html.escape(p)}</p>" for p in paragraphs
    )
    return {"": body}


def build_receipt_pages(order_id: str, order_total: str) -> dict[str, str | PageRenderer]:
    """Build a local order receipt page for ``cross-web-to-note``."""
    page = (
        "<h1>Order Receipt</h1>"
        f"<p><strong>Order ID:</strong> {html.escape(order_id)}</p>"
        "<table border='1' cellpadding='8'>"
        "<tr><th>Item</th><th>Amount</th></tr>"
        "<tr><td>Desk Lamp</td><td>$89.00</td></tr>"
        "<tr><td>USB-C Hub</td><td>$45.50</td></tr>"
        "<tr><td>Shipping</td><td>$8.35</td></tr>"
        f"<tr><th>Order Total</th><th>{html.escape(order_total)}</th></tr>"
        "</table>"
    )
    return {"": page}
