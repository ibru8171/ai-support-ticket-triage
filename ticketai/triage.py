"""Ticket triage: category classifier (Claude or scikit-learn) + priority, sentiment and routing."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

from .data import CATEGORIES, generate_tickets
from .llm import generate_structured

TEAMS = {
    "billing": "Finance & Billing",
    "technical": "Technical Support (L2)",
    "account": "Account Security",
    "shipping": "Logistics",
    "refund": "Returns & Refunds",
    "product_inquiry": "Sales / Pre-sales",
}

SLA_HOURS = {"P1": 4, "P2": 24, "P3": 72}

_URGENT = r"\b(urgent|asap|immediately|today|right now|emergency|critical|legal|fraud|hacked|" \
    r"accessed my account|deducted|charged twice|unknown charge)\b"
_NEGATIVE = r"\b(frustrat\w*|angry|terrible|worst|unacceptable|disappoint\w*|annoy\w*|ridiculous|" \
    r"never|not working|crash\w*|damaged|wrong|failed|still)\b"
_POSITIVE = r"\b(thanks?|thank you|great|love|appreciate|kindly)\b"


@dataclass
class TriageResult:
    category: str
    confidence: float
    priority: str
    sentiment: str
    team: str
    sla_hours: int
    reasons: list[str] = field(default_factory=list)
    summary: str = ""
    source: str = "ML model"


class TicketAnalysis(BaseModel):
    category: Literal["billing", "technical", "account", "shipping", "refund", "product_inquiry"]
    priority: Literal["P1", "P2", "P3"] = Field(
        description="P1: security, money lost, service down or very angry customer; "
                    "P2: money-related or blocked customer; P3: questions and minor issues"
    )
    sentiment: Literal["negative", "neutral", "positive"]
    summary: str = Field(description="One-line summary of the issue for the agent")
    reasons: list[str] = Field(description="Short reasons for the priority")


SYSTEM_PROMPT = """You triage customer-support tickets for an e-commerce / SaaS company.
Categories: billing (charges, invoices, payments), technical (bugs, errors, performance),
account (login, password, security, profile), shipping (delivery, tracking, address),
refund (returns, cancellations, money back, exchanges), product_inquiry (pre-sales questions,
plans, features, pricing). Choose the single best category and a priority."""


def sentiment(text: str) -> str:
    neg = len(re.findall(_NEGATIVE, text, re.I))
    pos = len(re.findall(_POSITIVE, text, re.I))
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    return "neutral"


def priority(text: str, category: str, mood: str) -> tuple[str, list[str]]:
    reasons = []
    urgent = re.findall(_URGENT, text, re.I)
    if urgent:
        reasons.append("urgent wording: " + ", ".join(sorted({u.lower() for u in urgent})))
    if category == "account" and re.search(r"\b(hacked|accessed|fraud)\b", text, re.I):
        reasons.append("possible security issue")
    if mood == "negative":
        reasons.append("negative sentiment")
    if len(reasons) >= 2 or "possible security issue" in reasons:
        return "P1", reasons
    if reasons or category in {"billing", "refund"}:
        return "P2", reasons or ["money-related request"]
    return "P3", ["standard request"]


class TicketClassifier:
    """TF-IDF + logistic regression. Pass your own labelled DataFrame (text, category) to retrain."""

    def __init__(self, data: Optional[pd.DataFrame] = None, seed: int = 42):
        data = generate_tickets(seed=seed) if data is None else data.dropna(subset=["text", "category"])
        unknown = set(data["category"]) - set(CATEGORIES)
        if unknown:
            raise ValueError(f"Unknown categories: {', '.join(sorted(unknown))}. Use: {', '.join(CATEGORIES)}")
        if "template" in data:
            # Hold out whole sentence patterns so the score reflects unseen wording.
            split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
            train_idx, test_idx = next(split.split(data, groups=data["template"]))
            train, test = data.iloc[train_idx], data.iloc[test_idx]
            test = test[test["template"] != "keywords"]
        else:
            train, test = train_test_split(data, test_size=0.2, random_state=seed, stratify=data["category"])
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=2000)),
        ])
        self.pipeline.fit(train["text"], train["category"])
        predicted = self.pipeline.predict(test["text"])
        self.metrics = {
            "accuracy": round(float(accuracy_score(test["category"], predicted)), 3),
            "macro_f1": round(float(f1_score(test["category"], predicted, average="macro")), 3),
            "test_size": int(len(test)),
        }
        # Final model uses all the data.
        self.pipeline.fit(data["text"], data["category"])

    def triage(self, text: str, use_llm: bool = False) -> TriageResult:
        if not text.strip():
            raise ValueError("The ticket is empty.")
        if use_llm:
            analysis = generate_structured(SYSTEM_PROMPT, f"<ticket>\n{text}\n</ticket>", TicketAnalysis,
                                           max_tokens=2000)
            if analysis is not None:
                return TriageResult(analysis.category, 1.0, analysis.priority, analysis.sentiment,
                                    TEAMS[analysis.category], SLA_HOURS[analysis.priority],
                                    analysis.reasons, analysis.summary, source="Claude")
        proba = self.pipeline.predict_proba([text])[0]
        best = int(proba.argmax())
        category = str(self.pipeline.classes_[best])
        mood = sentiment(text)
        level, reasons = priority(text, category, mood)
        return TriageResult(category, round(float(proba[best]), 3), level, mood,
                            TEAMS[category], SLA_HOURS[level], reasons)

    def triage_many(self, texts: list[str]) -> pd.DataFrame:
        """Fast batch triage with the local model (no API cost)."""
        rows = []
        for text in texts:
            r = self.triage(str(text))
            rows.append({"text": text, "category": r.category, "confidence": r.confidence,
                         "priority": r.priority, "sentiment": r.sentiment, "team": r.team,
                         "sla_hours": r.sla_hours, "reasons": "; ".join(r.reasons)})
        return pd.DataFrame(rows).sort_values(["priority", "confidence"], ascending=[True, False])
