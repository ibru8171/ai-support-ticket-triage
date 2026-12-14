import os

os.environ["AI_OFFLINE"] = "1"

import pandas as pd
import pytest

from ticketai import TicketClassifier, draft_reply

MODEL = TicketClassifier()


@pytest.mark.parametrize("text,category", [
    ("my parcel never showed up and it has been two weeks", "shipping"),
    ("I think someone hacked my account, I see logins from another city", "account"),
    ("can I get a student discount on the pro plan?", "product_inquiry"),
    ("the export to excel throws an error 500", "technical"),
    ("I returned the shoes last week, where is my money back?", "refund"),
])
def test_unseen_wording(text, category):
    assert MODEL.triage(text).category == category


def test_generalisation_metric():
    assert MODEL.metrics["accuracy"] > 0.7


def test_priority_rules():
    assert MODEL.triage("Someone hacked my account and changed my password!").priority == "P1"
    assert MODEL.triage("Does the Pro plan include the dashboard feature?").priority == "P3"


def test_batch_and_reply():
    frame = MODEL.triage_many(["Where is my order 4471?", "App crashes on launch, terrible"])
    assert set(frame.columns) >= {"category", "priority", "team"}
    result = MODEL.triage("App crashes on launch, this is terrible")
    reply, source = draft_reply("App crashes on launch, this is terrible", result)
    assert source == "Template" and "sorry" in reply.lower()


def test_retrain_on_custom_data():
    data = pd.DataFrame({
        "text": ["invoice wrong", "card charged twice", "app crash", "error on login page"] * 10,
        "category": ["billing", "billing", "technical", "technical"] * 10,
    })
    custom = TicketClassifier(data)
    assert custom.triage("charged twice on my card").category == "billing"


def test_rejects_unknown_category():
    with pytest.raises(ValueError):
        TicketClassifier(pd.DataFrame({"text": ["a", "b"], "category": ["x", "y"]}))
