"""
Demo 8 – Resumable AI Procurement Agent (LangGraph Persistence + Interrupt)

Scenario: An AI agent handles purchase requests. When a purchase exceeds
€10,000 it must pause for manager approval — which may come hours or days later.

The graph:

  START → lookup_vendors → fetch_pricing → compare_quotes
        → request_approval (INTERRUPTS here — process exits!)
        → submit_purchase_order → notify_employee → END

To simulate a real-world "late second invocation" across process restarts,
we use SqliteSaver (file-based checkpoint) and two CLI modes:

  python demo8.1-purchase-agent.py              # First run  — steps 1-3, then suspends
  python demo8.1-purchase-agent.py --resume     # Second run — manager approves, steps 5-6

Between the two runs the Python process exits completely.  The full agent
state (vendor data, pricing, chosen quote) survives on disk in SQLite.
"""

import sys
import os
import sqlite3
import time
from typing import Annotated, TypedDict
import requests
import re
from typing import is_typeddict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool

# ─── State ────────────────────────────────────────────────────────────────────

class ProcurementState(TypedDict):
    request: str
    quantity: int
    category: str
    vendors: list[dict]
    quotes: list[dict]
    best_quote: dict
    approval_status: str
    rejection_reason: str
    po_number: str
    notification: str


# ─── LLM (used only for the notification step to make it feel "agentic") ─────

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

def extract_quantity(request_text: str) -> int:
    match = re.search(r"\b(\d+)\b", request_text)
    return int(match.group(1)) if match else 1


def detect_category(request_text: str) -> str:
    text = request_text.lower()
    if "smartphone" in text or "phone" in text:
        return "smartphones"
    return "laptops"


def get_fallback_product(category: str) -> dict:
    if category == "smartphones":
        return {
            "title": "Fallback Smartphone",
            "price": 399,
            "availabilityStatus": "In Stock",
        }
    return {
        "title": "Fallback Laptop",
        "price": 899,
        "availabilityStatus": "In Stock",
    }


def delivery_days_from_availability(availability_status: str) -> int:
    status = (availability_status or "").lower()

    if "in stock" in status:
        return 5
    if "low stock" in status:
        return 10
    if "backorder" in status or "out of stock" in status:
        return 30

    return 14  # default if status is unknown

@tool
def get_unit_price(vendor: str, category: str) -> dict:
    """
    Get the cheapest available product and its unit price from dummyjson
    for the requested category.
    """
    url = f"https://dummyjson.com/products/category/{category}"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        products = data.get("products", [])

        eligible_products = []
        for product in products:
            availability = product.get("availabilityStatus", "")
            delivery_days = delivery_days_from_availability(availability)

            if delivery_days <= 14:
                eligible_products.append(product)

        if not eligible_products:
            print(f"   Warning: no product available within 2 weeks for {category}. Using fallback.")
            fallback = get_fallback_product(category)
            return {
                "vendor": vendor,
                "product_name": fallback["title"],
                "unit_price": float(fallback["price"]),
                "delivery_days": 14,
                "availability_status": fallback["availabilityStatus"],
                "warning": "No API match found within 2 weeks; used fallback product.",
            }

        cheapest = min(eligible_products, key=lambda p: p.get("price", float("inf")))
        return {
            "vendor": vendor,
            "product_name": cheapest.get("title", "Unknown Product"),
            "unit_price": float(cheapest.get("price", 0)),
            "delivery_days": delivery_days_from_availability(cheapest.get("availabilityStatus", "")),
            "availability_status": cheapest.get("availabilityStatus", "Unknown"),
        }

    except Exception as e:
        print(f"   Warning: API lookup failed for {category}: {e}. Using fallback.")
        fallback = get_fallback_product(category)
        return {
            "vendor": vendor,
            "product_name": fallback["title"],
            "unit_price": float(fallback["price"]),
            "delivery_days": 14,
            "availability_status": fallback["availabilityStatus"],
            "warning": f"API failure; used fallback product. Error: {e}",
        }
    

llm_with_tools = llm.bind_tools([get_unit_price])

# ─── Node functions ──────────────────────────────────────────────────────────

def lookup_vendors(state: ProcurementState) -> dict:
    print("\n[Step 1] Looking up approved vendors...")

    category = detect_category(state["request"])
    quantity = extract_quantity(state["request"])

    time.sleep(1)

    vendors = [
        {"name": "Dell", "id": "V-001", "category": category, "rating": 4.5},
        {"name": "Lenovo", "id": "V-002", "category": category, "rating": 4.3},
        {"name": "HP", "id": "V-003", "category": category, "rating": 4.1},
    ]

    for v in vendors:
        print(f"   Found vendor: {v['name']} (rating {v['rating']})")

    print(f"   Parsed quantity: {quantity}")
    print(f"   Parsed category: {category}")

    return {
        "vendors": vendors,
        "quantity": quantity,
        "category": category,
    }


def fetch_pricing(state: ProcurementState) -> dict:
    print("\n[Step 2] Fetching pricing from suppliers...")
    time.sleep(1)

    quantity = state["quantity"]
    category = state["category"]
    quotes = []

    for vendor in state["vendors"]:
        vendor_name = vendor["name"]

        tool_result = get_unit_price.invoke({
            "vendor": vendor_name,
            "category": category,
        })

        total = tool_result["unit_price"] * quantity

        quote = {
            "vendor": vendor_name,
            "product_name": tool_result["product_name"],
            "unit_price": tool_result["unit_price"],
            "quantity": quantity,
            "total": total,
            "delivery_days": tool_result["delivery_days"],
            "availability_status": tool_result["availability_status"],
        }

        if "warning" in tool_result:
            quote["warning"] = tool_result["warning"]

        quotes.append(quote)

        print(
            f"   {vendor_name}: {quote['product_name']} | "
            f"€{quote['unit_price']}/unit x {quantity} = €{quote['total']:,} "
            f"({quote['delivery_days']} day delivery)"
        )

    return {"quotes": quotes}

def compare_quotes(state: ProcurementState) -> dict:
    print("\n[Step 3] Comparing quotes...")
    time.sleep(0.5)

    best = min(state["quotes"], key=lambda q: (q["total"], q["delivery_days"]))

    print(f"   Best quote: {best['vendor']} - {best['product_name']} at €{best['total']:,}")
    print(f"   Delivery: {best['delivery_days']} business days")

    return {"best_quote": best}


def needs_approval(state: ProcurementState) -> str:
    if state["best_quote"]["total"] > 10_000:
        return "approval_required"
    return "auto_approve"

def request_approval(state: ProcurementState) -> dict:
    best = state["best_quote"]
    quantity = best["quantity"]
    category_label = state["category"]

    print("\n[Step 4] Order exceeds €10,000 — manager approval required!")
    print("   Sending approval request to manager...")

    amount_str = f"€{best['total']:,}"
    delivery_str = f"{best['delivery_days']} business days"
    item_line = f"{quantity} {category_label} ({best['product_name']})"

    print("   ┌─────────────────────────────────────────────┐")
    print("   │  APPROVAL NEEDED                            │")
    print(f"   │  Vendor:   {best['vendor']:<33}│")
    print(f"   │  Product:  {best['product_name'][:33]:<33}│")
    print(f"   │  Amount:   {amount_str:<33}│")
    print(f"   │  Items:    {item_line[:33]:<33}│")
    print(f"   │  Delivery: {delivery_str:<33}│")
    print("   └─────────────────────────────────────────────┘")

    decision = interrupt({
        "message": (
            f"Approve purchase of {quantity} {category_label} "
            f"({best['product_name']}) from {best['vendor']} "
            f"for €{best['total']:,}?"
        ),
        "vendor": best["vendor"],
        "product_name": best["product_name"],
        "amount": best["total"],
    })

    print(f"\n[Step 4] Manager responded: {decision}")
    return {"approval_status": decision}

def route_after_approval(state: ProcurementState) -> str:
    status = state.get("approval_status", "").lower()

    if "reject" in status:
        return "rejected"
    return "approved"


def submit_purchase_order(state: ProcurementState) -> dict:
    print("\n[Step 5] Submitting purchase order to ERP system...")
    time.sleep(1)

    po_number = "PO-2026-00342"

    print(f"   Purchase order created: {po_number}")
    print(f"   Vendor: {state['best_quote']['vendor']}")
    print(f"   Product: {state['best_quote']['product_name']}")
    print(f"   Amount: €{state['best_quote']['total']:,}")

    return {"po_number": po_number}


def handle_rejection(state: ProcurementState) -> dict:
    print("\n[Step 5] Purchase rejected by manager. Skipping purchase order.")

    status = state.get("approval_status", "Rejected")
    return {
        "po_number": "",
        "rejection_reason": status,
    }

def notify_employee(state: ProcurementState) -> dict:
    print("\n[Step 6] Notifying employee...")

    quantity = state["best_quote"]["quantity"]
    category_label = state["category"]
    product_name = state["best_quote"]["product_name"]
    vendor = state["best_quote"]["vendor"]
    total = state["best_quote"]["total"]
    delivery_days = state["best_quote"]["delivery_days"]

    rejected = "reject" in state.get("approval_status", "").lower()

    if rejected:
        prompt = (
            f"Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request was rejected by the manager. "
            f"Request details: {quantity} {category_label}, suggested product {product_name}, "
            f"vendor {vendor}, total €{total:,}. "
            f"Reason: {state.get('rejection_reason', state.get('approval_status', 'Rejected'))}. "
            f"Be empathetic but concise."
        )
    else:
        prompt = (
            f"Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request has been approved and processed. "
            f"Details: {quantity} {category_label}, product {product_name}, vendor {vendor}, "
            f"€{total:,}, PO number {state['po_number']}, delivery in {delivery_days} business days."
        )

    response = llm.invoke(prompt)
    notification = response.content

    print("   Employee notification sent:")
    print(f'   "{notification}"')

    return {"notification": notification}

# ─── Build the graph ─────────────────────────────────────────────────────────
#
#   START → lookup_vendors → fetch_pricing → compare_quotes
#         → request_approval (INTERRUPT)
#         → submit_purchase_order → notify_employee → END


builder = StateGraph(ProcurementState)
builder.add_node("lookup_vendors", lookup_vendors)
builder.add_node("fetch_pricing", fetch_pricing)
builder.add_node("compare_quotes", compare_quotes)
builder.add_node("request_approval", request_approval)
builder.add_node("submit_purchase_order", submit_purchase_order)
builder.add_node("handle_rejection", handle_rejection)
builder.add_node("notify_employee", notify_employee)

builder.add_edge(START, "lookup_vendors")
builder.add_edge("lookup_vendors", "fetch_pricing")
builder.add_edge("fetch_pricing", "compare_quotes")



builder.add_conditional_edges(
    "compare_quotes",
    needs_approval,
    {
        "approval_required": "request_approval",
        "auto_approve": "submit_purchase_order",
    },
)

builder.add_conditional_edges(
    "request_approval",
    route_after_approval,
    {
        "approved": "submit_purchase_order",
        "rejected": "handle_rejection",
    },
)

builder.add_edge("submit_purchase_order", "notify_employee")
builder.add_edge("handle_rejection", "notify_employee")
builder.add_edge("notify_employee", END)


# ─── Checkpointer (SQLite — survives process restarts!) ──────────────────────

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "procurement_checkpoints.db")
THREAD_ID = "procurement-thread-1"
config = {"configurable": {"thread_id": THREAD_ID}}


# ─── Main ────────────────────────────────────────────────────────────────────

def run_first_invocation(graph):
    """First run: employee submits request, agent does steps 1-3, then suspends."""
    print("=" * 60)
    print("  FIRST INVOCATION — Employee submits purchase request")
    print("=" * 60)
    print("\nEmployee request: \"Order 50 laptops for the new engineering team\"")

    result = graph.invoke(
        {"request": "Order 50 laptops for the new engineering team"},
        config,
    )

    # After interrupt, the graph returns with __interrupt__ info
    print("\n" + "=" * 60)
    print("AGENT SUSPENDED — waiting for manager approval")
    print("=" * 60)
    print("\n  The agent process can now exit completely.")
    print("  All state (vendors, pricing, best quote) is frozen in SQLite.")
    print(f"  Checkpoint DB: {DB_PATH}")
    print(f"  Thread ID: {THREAD_ID}")
    print("\n  In a real system, the manager gets a Slack/email notification.")
    print("  They might respond hours or even days later.\n")
    print("  To resume, run:")
    print(f"    python {os.path.basename(__file__)} --resume\n")


def run_second_invocation(graph):
    """Second run: manager approves, agent wakes up at step 5 with full context."""
    print("=" * 60)
    print("  SECOND INVOCATION — Manager approves (maybe days later!)")
    print("=" * 60)

    # Show that the state survived the process restart
    saved_state = graph.get_state(config)
    if not saved_state or not saved_state.values:
        print("\nNo saved state found! Run without --resume first.")
        return

    print("\nLoading state from checkpoint...")
    print(f"  ✓ Request: {saved_state.values.get('request', 'N/A')}")
    print(f"  ✓ Vendors found: {len(saved_state.values.get('vendors', []))}")
    print(f"  ✓ Quotes received: {len(saved_state.values.get('quotes', []))}")
    best = saved_state.values.get("best_quote", {})
    print(f"  ✓ Best quote: {best.get('vendor', 'N/A')} at €{best.get('total', 0):,}")
    print(f"\n  Steps 1-3 are NOT re-executed — their output is in the checkpoint!\n")

    # Resume with the manager's approval
    print("Manager clicks [APPROVE] ...")
    time.sleep(1)

    result = graph.invoke(
        Command(resume="Rejected — over budget"),
        config,
    )

    print("\n" + "=" * 60)
    print("PROCUREMENT COMPLETE")
    print("=" * 60)
    print(f"\n  PO Number:    {result.get('po_number', 'N/A')}")
    print(f"  Vendor:       {result.get('best_quote', {}).get('vendor', 'N/A')}")
    print(f"  Total:        €{result.get('best_quote', {}).get('total', 0):,}")
    print(f"  Approval:     {result.get('approval_status', 'N/A')}")
    print()


if __name__ == "__main__":
    resume_mode = "--resume" in sys.argv

    # Clean start if not resuming
    if not resume_mode and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"(Cleaned up old checkpoint DB)")

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    try:
        if resume_mode:
            run_second_invocation(graph)
        else:
            run_first_invocation(graph)
    finally:
        conn.close()
