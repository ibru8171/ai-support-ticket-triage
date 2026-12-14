"""Drafts a customer reply for an agent to review (Claude, or template fallback)."""
from __future__ import annotations

from .llm import generate_text
from .triage import TriageResult

# Edit these to match your company's real policies; Claude only uses what is written here.
KNOWLEDGE_BASE = {
    "billing": "Duplicate charges are reversed within 5-7 business days after verification. "
               "Invoices can be downloaded from Settings > Billing. Card details are updated under Payment methods.",
    "technical": "Ask for device, OS/browser version and a screenshot. First steps: update the app, clear cache, "
                 "log out and back in. Known issues are listed on the status page.",
    "account": "Password resets expire after 30 minutes; check spam. Locked accounts unlock after 30 minutes or "
               "via support after identity verification. Suspected unauthorised access: reset password, enable 2FA, "
               "and security will review recent activity within 4 hours.",
    "shipping": "Standard delivery takes 3-7 business days, express 1-2. Address changes are possible until the "
                "order ships. Lost-package claims are opened after the courier investigation (up to 48 hours).",
    "refund": "Returns are accepted within 30 days in original condition. Refunds reach the original payment method "
              "5-7 business days after approval. Exchanges for size are free.",
    "product_inquiry": "Plans: Basic, Pro, Business, Enterprise; upgrades take effect immediately and are prorated. "
                       "Student and non-profit discounts are 30% with valid proof. Warranty is 1 year.",
}

SYSTEM_PROMPT = """You are a senior customer support agent. Draft a reply to the customer's ticket.
Rules:
- Be warm, concise and specific (under 150 words). Acknowledge the issue first.
- Use ONLY the policy notes provided; never promise anything they don't say.
- If information is missing (order number, screenshot, etc.), ask for it.
- For negative sentiment, apologise sincerely once.
- End with a clear next step and the expected timeline.
- Output only the reply text, signed as "Customer Support Team"."""

_TEMPLATES = {
    "billing": "Thank you for reaching out about your billing concern. We've passed it to our Finance team, who "
               "will verify the charge. If a duplicate or incorrect charge is confirmed, it will be reversed within "
               "5-7 business days. Could you share the invoice or transaction ID to speed this up?",
    "technical": "Thanks for reporting this. To help our technical team, please share your device, OS/browser "
                 "version and a screenshot of the issue. Meanwhile, updating the app and logging out and back in "
                 "often fixes it.",
    "account": "Thanks for contacting us about your account. For your security, please reset your password and "
               "enable two-factor authentication. Our Account Security team will review your account and get back "
               "to you shortly.",
    "shipping": "Thank you for your patience. We've asked our logistics team to check the status of your order. "
                "Please confirm your order number and we'll update you within 48 hours.",
    "refund": "Thanks for getting in touch about your refund. Returns are accepted within 30 days, and approved "
              "refunds reach your original payment method in 5-7 business days. Please share your order number "
              "so we can check the status.",
    "product_inquiry": "Thanks for your interest! Our team will send you the details you asked about. You can "
                       "upgrade at any time; changes take effect immediately and are prorated.",
}


def draft_reply(ticket: str, triage: TriageResult) -> tuple[str, str]:
    """Return (reply, source) where source is 'Claude' or 'Template'."""
    prompt = (
        f"Ticket category: {triage.category}\nPriority: {triage.priority}\n"
        f"Customer sentiment: {triage.sentiment}\n"
        f"Policy notes: {KNOWLEDGE_BASE[triage.category]}\n\n"
        f"<ticket>\n{ticket}\n</ticket>"
    )
    text = generate_text(SYSTEM_PROMPT, prompt, max_tokens=2000)
    if text:
        return text, "Claude"
    apology = "We're sorry for the trouble this has caused. " if triage.sentiment == "negative" else ""
    return f"Hello,\n\n{apology}{_TEMPLATES[triage.category]}\n\nBest regards,\nCustomer Support Team", "Template"
