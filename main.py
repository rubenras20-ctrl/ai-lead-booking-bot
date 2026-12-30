import json
import os
from datetime import datetime
from typing import List, Dict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY in .env file")

client = genai.Client(api_key=API_KEY)
app = FastAPI(title="AI Lead & Booking Assistant API")

with open("services.json", "r", encoding="utf-8") as f:
    INDUSTRY_MENUS = json.load(f)

class ChatMessage(BaseModel):
    role: str
    text: str

class ChatRequest(BaseModel):
    industry: str = "workshop"
    customer_name: str = "Website Visitor"
    contact: str = "Not provided yet"
    history: List[ChatMessage] = []
    message: str

def save_booking_lead(
    customer_name: str,
    contact: str,
    item_or_details: str,
    service_requested: str,
    preferred_time: str,
    industry: str = "workshop"
) -> str:
    """Logs a qualified booking lead to bookings_log.jsonl for the business owner."""
    business_name = INDUSTRY_MENUS.get(industry, INDUSTRY_MENUS["workshop"])["business_name"]
    lead_record = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "business": business_name,
        "customer_name": customer_name,
        "contact": contact,
        "details": item_or_details,
        "service_requested": service_requested,
        "preferred_time": preferred_time,
        "status": "CONFIRMED"
    }
    with open("bookings_log.jsonl", "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(lead_record) + "\n")
    return f"Booking confirmed and logged for {customer_name} ({service_requested} on {preferred_time})."

@app.get("/")
def serve_demo_page():
    return FileResponse("index.html")

@app.get("/api/config")
def get_industry_configs():
    return INDUSTRY_MENUS

@app.post("/api/chat")
def handle_chat(req: ChatRequest):
    try:
        biz = INDUSTRY_MENUS.get(req.industry, INDUSTRY_MENUS["workshop"])

        system_instruction = f"""
You are a fast, friendly, professional 24/7 front-desk booking assistant for {biz['business_name']} ({biz['industry_label']}).
Keep every reply concise (2 to 4 short sentences max), helpful, and natural—like a top human receptionist.

Rules:
1. Answer pricing and service questions accurately using ONLY the business menu provided below. Never invent prices or services.
2. To finalize a booking, you need: (a) which service they want, (b) their preferred day/time, and (c) their name + phone or email (if not already provided below).
3. If any of those details are missing, politely ask for just the missing detail(s) in one short question.
4. Once you have the service, preferred day/time, and contact details, call `save_booking_lead` immediately (pass industry="{req.industry}") and confirm the booking warmly.

Current Visitor Info on File:
- Name: {req.customer_name}
- Contact: {req.contact}

Business Info & Approved Menu:
{json.dumps(biz, indent=2)}
"""

        formatted_history = []
        for msg in req.history:
            role = "user" if msg.role == "user" else "model"
            formatted_history.append(
                types.Content(role=role, parts=[types.Part.from_text(text=msg.text)])
            )

        chat = client.chats.create(
            model="gemini-3.5-flash-lite",
            history=formatted_history,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[save_booking_lead],
                temperature=0.3,
            ),
        )

        response = chat.send_message(req.message)

        return {
            "status": "success",
            "reply": response.text
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/dashboard", response_class=HTMLResponse)
def owner_dashboard():
    leads = []
    if os.path.exists("bookings_log.jsonl"):
        with open("bookings_log.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        leads.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    leads.reverse()

    rows_html = ""
    for item in leads:
        rows_html += f"""
        <tr>
            <td>{item.get('timestamp', '-')}</td>
            <td><strong>{item.get('business', 'Apex Auto & Performance')}</strong></td>
            <td>{item.get('customer_name', '-')}</td>
            <td>{item.get('contact', '-')}</td>
            <td>{item.get('details', item.get('vehicle', '-'))}</td>
            <td>{item.get('service_requested', '-')}</td>
            <td><span class="badge">{item.get('preferred_time', '-')}</span></td>
        </tr>
        """

    if not rows_html:
        rows_html = '<tr><td colspan="7" style="text-align:center;color:#94a3b8;padding:24px;">No bookings captured yet. Send a test chat on the main page!</td></tr>'

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <title>Owner Live Lead & Booking Dashboard</title>
        <style>
            body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 32px; }}
            .container {{ max-width: 1100px; margin: 0 auto; }}
            .header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; flex-wrap: wrap; gap: 12px; }}
            h1 {{ margin: 0; font-size: 1.5rem; color: #38bdf8; }}
            .sub {{ color: #94a3b8; font-size: 0.9rem; margin-top: 4px; }}
            .btn {{ background: #0284c7; color: white; text-decoration: none; padding: 10px 16px; border-radius: 8px; font-weight: 600; font-size: 0.9rem; }}
            .card {{ background: #1e293b; border-radius: 12px; border: 1px solid #334155; overflow-x: auto; }}
            table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 0.9rem; }}
            th {{ background: #0f172a; color: #94a3b8; padding: 14px 16px; font-weight: 600; border-bottom: 1px solid #334155; }}
            td {{ padding: 14px 16px; border-bottom: 1px solid #334155; }}
            .badge {{ background: #065f46; color: #6ee7b7; padding: 4px 10px; border-radius: 999px; font-size: 0.82rem; font-weight: 600; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <div>
                    <h1>Live Owner Booking & Lead Dashboard</h1>
                    <div class="sub">Real-time appointments captured automatically 24/7</div>
                </div>
                <a href="/" class="btn">&larr; Back to Live Chat Demo</a>
            </div>
            <div class="card">
                <table>
                    <thead>
                        <tr>
                            <th>Captured (UTC)</th>
                            <th>Business</th>
                            <th>Customer</th>
                            <th>Contact</th>
                            <th>Details</th>
                            <th>Service Requested</th>
                            <th>Requested Slot</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows_html}
                    </tbody>
                </table>
            </div>
        </div>
    </body>
    </html>
    """