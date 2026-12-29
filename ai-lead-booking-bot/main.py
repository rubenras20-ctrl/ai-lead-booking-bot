import json
import os
from datetime import datetime
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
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
    BUSINESS_DATA = json.load(f)

class CustomerInquiry(BaseModel):
    customer_name: str
    contact: str
    vehicle_or_item: str
    message: str

def save_booking_lead(customer_name: str, contact: str, vehicle: str, service_requested: str, preferred_time: str) -> str:
    """Logs a qualified booking lead to bookings_log.jsonl for the business owner."""
    lead_record = {
        "timestamp": datetime.utcnow().isoformat(),
        "customer_name": customer_name,
        "contact": contact,
        "vehicle": vehicle,
        "service_requested": service_requested,
        "preferred_time": preferred_time,
        "status": "PENDING_CONFIRMATION"
    }
    with open("bookings_log.jsonl", "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(lead_record) + "\n")
    return f"Booking logged for {customer_name} ({vehicle}) - {service_requested} at {preferred_time}."

SYSTEM_INSTRUCTION = f"""
You are a fast, friendly, professional front-desk booking assistant for {BUSINESS_DATA['business_name']}.
Your job is to reply to incoming customer inquiries in under 3 short sentences:
1. Answer their pricing or service question accurately using ONLY the provided business menu below.
2. Never invent prices or services not listed in the menu.
3. Ask for their preferred day/time if they haven't given one, OR call `save_booking_lead` immediately if they provided a preferred day/time.

Business Info & Menu:
{json.dumps(BUSINESS_DATA, indent=2)}
"""

@app.get("/")
def serve_demo_page():
    return FileResponse("index.html")

@app.post("/webhook/inquiry")
def handle_inquiry(inquiry: CustomerInquiry):
    try:
        prompt = (
            f"Customer Name: {inquiry.customer_name}\n"
            f"Contact: {inquiry.contact}\n"
            f"Vehicle/Details: {inquiry.vehicle_or_item}\n"
            f"Message: {inquiry.message}"
        )

        chat = client.chats.create(
            model="gemini-3.5-flash-lite",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[save_booking_lead],
                temperature=0.3,
            ),
        )
        response = chat.send_message(prompt)

        return {
            "status": "success",
            "business": BUSINESS_DATA["business_name"],
            "reply": response.text
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))