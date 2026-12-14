"""Synthetic customer-support tickets for training and demos."""
from __future__ import annotations

import random

import pandas as pd

CATEGORIES = {
    "billing": [
        "I was charged twice for my {plan} subscription this month",
        "My invoice shows the wrong amount, please check invoice {num}",
        "Why did my card get charged {amount} when my plan costs less",
        "I need a GST invoice for my last payment",
        "Payment failed but money was deducted from my bank account",
        "How do I update the credit card used for billing",
        "There is an unknown charge of {amount} on my statement",
    ],
    "technical": [
        "The app crashes every time I open the {feature} page",
        "I get error code {num} when I try to upload a file",
        "The website is very slow and keeps timing out",
        "Sync is not working between my phone and laptop",
        "The {feature} button does nothing when I click it",
        "Login page shows a blank screen after the latest update",
        "Notifications stopped working on my Android phone",
    ],
    "account": [
        "I forgot my password and the reset email never arrives",
        "Please help me change the email address on my account",
        "My account is locked after too many login attempts",
        "How can I delete my account and all my data",
        "I want to add another user to my {plan} account",
        "Two-factor authentication code is not being received",
        "Someone else may have accessed my account",
    ],
    "shipping": [
        "My order {num} has not arrived yet, it has been {days} days",
        "The tracking link for my order is not updating",
        "Can I change the delivery address for order {num}",
        "The courier marked my package delivered but I did not receive it",
        "When will my order ship, I paid for express delivery",
        "My package arrived damaged and the box was open",
        "Do you deliver to my pincode {num}",
    ],
    "refund": [
        "I want to return the product and get a refund",
        "I cancelled my order {num} but have not received my refund",
        "The item is not as described, I need my money back",
        "How long does a refund take to reach my bank account",
        "I received the wrong size, can I exchange it",
        "Please cancel my {plan} subscription and refund this month",
        "Refund for order {num} was approved {days} days ago but not credited",
    ],
    "product_inquiry": [
        "Does the {plan} plan include the {feature} feature",
        "Is this product compatible with iPhone and Android",
        "What is the warranty period for this product",
        "Do you offer discounts for students or non-profits",
        "Can I upgrade from the basic plan to {plan} later",
        "Is there a bulk pricing option for teams of {days} people",
        "When will the {feature} feature be available in my country",
    ],
}

# Vocabulary per category; mixed into training data so the model generalises
# beyond the template sentences above.
KEYWORDS = {
    "billing": ["charged", "charge", "invoice", "billing", "payment", "card", "deducted", "amount",
                "statement", "bill", "GST", "tax", "overcharged", "debit", "transaction", "fee", "price"],
    "technical": ["error", "crash", "bug", "not working", "slow", "loading", "app", "website", "update",
                  "screen", "sync", "upload", "button", "freeze", "page", "server", "broken", "glitch"],
    "account": ["password", "login", "log in", "account", "email", "locked", "username", "profile",
                "two-factor", "OTP", "verification", "hacked", "access", "sign in", "delete account"],
    "shipping": ["order", "delivery", "delivered", "package", "parcel", "courier", "tracking", "shipped",
                 "address", "arrive", "dispatch", "shipment", "late", "pincode", "warehouse"],
    "refund": ["refund", "return", "money back", "cancel", "cancelled", "exchange", "credited",
               "replacement", "wrong item", "reimburse", "returned", "not as described"],
    "product_inquiry": ["price", "plan", "feature", "compatible", "warranty", "discount", "upgrade",
                        "available", "specifications", "pricing", "trial", "demo", "does it support"],
}

OPENERS = ["", "Hi, ", "Hello team, ", "Dear support, ", "Urgent: ", "Please help! ", "Good morning. "]
CLOSERS = ["", " Thanks.", " Please resolve asap.", " This is very frustrating.",
           " I need this fixed today.", " Kindly help.", " Waiting for your reply."]
FILL = {
    "plan": ["Premium", "Pro", "Business", "Family", "Enterprise"],
    "feature": ["reports", "export", "dashboard", "payments", "calendar", "chat"],
    "amount": ["Rs 999", "$49", "Rs 2,499", "$120", "Rs 450"],
    "num": ["4471", "88213", "ORD-5512", "1029", "560034", "E-403"],
    "days": ["5", "10", "12", "3", "20"],
}


def generate_tickets(per_template: int = 25, seed: int = 42) -> pd.DataFrame:
    """Columns: text, category, template (the sentence pattern a ticket came from)."""
    rng = random.Random(seed)
    rows = []
    for category, templates in CATEGORIES.items():
        for index, template in enumerate(templates):
            for _ in range(per_template):
                text = template.format(**{k: rng.choice(v) for k, v in FILL.items()})
                rows.append({"text": rng.choice(OPENERS) + text + rng.choice(CLOSERS),
                             "category": category, "template": f"{category}-{index}"})
        for _ in range(per_template * 3):
            words = rng.sample(KEYWORDS[category], k=rng.randint(2, 4))
            rows.append({"text": " ".join(words), "category": category, "template": "keywords"})
    rng.shuffle(rows)
    return pd.DataFrame(rows)
