"""Source-grounded logistics document lookup."""

import hashlib
import os
import time
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from openai import OpenAI, RateLimitError
from pydantic import BaseModel, Field

BASE_URL = "https://api.infrai.cc/v1"
COLLECTION = "logistics_documents"
DIMENSION = 1536


class InfraiError(Exception):
    def __init__(self, code: str, detail: Any, status: int):
        self.code, self.detail, self.status = code, detail, status
        super().__init__(code)


class Source(BaseModel):
    shipment_id: str
    kind: Literal["event", "pod", "exception"]
    reference: str
    text: str


class IndexRequest(BaseModel):
    shipment_id: str
    events: list[Source] = Field(default_factory=list)
    pods: list[Source] = Field(default_factory=list)
    exceptions: list[Source] = Field(default_factory=list)
    scanned_pdfs: list[str] = Field(default_factory=list, description="Base64-encoded PDF files")


class Question(BaseModel):
    shipment_id: str
    question: str


def choose_evidence(question: str, matches: list[dict[str, Any]]) -> dict[str, Any] | None:
    """An exception status needs exception evidence ahead of a delivery scan."""
    if not matches:
        return None
    exception_question = any(word in question.lower() for word in ("exception", "delay", "held", "issue"))
    if exception_question:
        for match in matches:
            if match.get("metadata", {}).get("kind") == "exception":
                return match
    return matches[0]


class LogisticsIndex:
    def __init__(self) -> None:
        self.key = os.environ["INFRAI_API_KEY"]
        self.http = httpx.Client(timeout=30)
        self.ai = OpenAI(api_key=self.key, base_url="https://api.infrai.cc/v1", max_retries=3)

    def call(self, method: str, path: str, body: dict[str, Any]) -> Any:
        headers = {"Authorization": f"Bearer {self.key}"}
        if method in ("POST", "PUT"):
            headers["Idempotency-Key"] = hashlib.sha256(
                (method + path + repr(body)).encode("utf-8")
            ).hexdigest()
        for attempt in range(5):
            try:
                response = self.http.request(method=method, url=BASE_URL + path, json=body, headers=headers)
            except httpx.RequestError as exc:
                raise RuntimeError("Infrai transport request failed") from exc
            if response.status_code == 429 and attempt < 4:
                delay = response.headers.get("Retry-After")
                try:
                    wait = max(0.0, float(delay)) if delay else 2 ** attempt
                except ValueError:
                    wait = 2 ** attempt
                time.sleep(wait)
                continue
            try:
                envelope = response.json()
            except ValueError as exc:
                raise RuntimeError("Invalid response envelope") from exc
            if not isinstance(envelope, dict) or "ok" not in envelope:
                raise RuntimeError("Invalid response envelope")
            if not envelope["ok"]:
                error = envelope.get("error") or {}
                raise InfraiError(str(error.get("code", "REQUEST_REJECTED")), error, response.status_code)
            if response.status_code >= 500:
                raise RuntimeError("Remote request failed")
            return envelope.get("data")
        raise RuntimeError("Retry limit reached")

    def embedding(self, text: str) -> list[float]:
        for attempt in range(5):
            try:
                result = self.ai.embeddings.create(model="text-embedding-3-small", input=text)
                return result.data[0].embedding
            except RateLimitError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("Retry limit reached")

    def index(self, request: IndexRequest) -> int:
        try:
            self.call("POST", "/v1/vector/collection/create", {
                "collection": COLLECTION, "dimension": DIMENSION, "metric": "cosine"
            })
        except InfraiError as exc:
            if exc.code not in ("ALREADY_EXISTS", "COLLECTION_ALREADY_EXISTS"):
                raise
        sources = request.events + request.pods + request.exceptions
        for i, pdf in enumerate(request.scanned_pdfs):
            result = self.call("POST", "/v1/pdf/ocr", {"pdf": pdf})
            if isinstance(result, dict):
                pages = result.get("pages")
                extracted = result.get("text") or (
                    "\n".join(page.get("text", "") for page in pages if isinstance(page, dict))
                    if isinstance(pages, list) else ""
                )
            else:
                extracted = result if isinstance(result, str) else ""
            if extracted.strip():
                sources.append(Source(shipment_id=request.shipment_id, kind="pod",
                                      reference=f"scan-{i + 1}", text=extracted))
        vectors = []
        for source in sources:
            if source.shipment_id != request.shipment_id:
                raise ValueError("All sources must belong to the requested shipment")
            identifier = hashlib.sha256(
                f"{source.shipment_id}:{source.kind}:{source.reference}".encode()
            ).hexdigest()
            vectors.append({"id": identifier, "embedding": self.embedding(source.text),
                            "metadata": source.model_dump()})
        if vectors:
            self.call("POST", "/v1/vector/upsert", {"collection": COLLECTION, "vectors": vectors})
        return len(vectors)

    def answer(self, request: Question) -> dict[str, Any]:
        result = self.call("POST", "/v1/vector/query", {
            "collection": COLLECTION, "embedding": self.embedding(request.question),
            "top_k": 8, "filter": {"shipment_id": request.shipment_id},
            "include_metadata": True,
        })
        matches = result.get("matches", []) if isinstance(result, dict) else []
        evidence = choose_evidence(request.question, matches)
        if evidence is None:
            return {"answer": "No matching shipment record found.", "source": None}
        source = evidence["metadata"]
        return {"answer": source["text"], "source": {
            "shipment_id": source["shipment_id"], "kind": source["kind"],
            "reference": source["reference"]}}


app = FastAPI(title="Logistics document questions")


@app.post("/shipments/index")
def index_shipment(request: IndexRequest) -> dict[str, int]:
    try:
        return {"indexed": LogisticsIndex().index(request)}
    except InfraiError as exc:
        raise HTTPException(status_code=exc.status if 400 <= exc.status < 500 else 502,
                            detail={"code": exc.code, "error": exc.detail}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/shipments/answer")
def answer_question(request: Question) -> dict[str, Any]:
    try:
        return LogisticsIndex().answer(request)
    except InfraiError as exc:
        raise HTTPException(status_code=exc.status if 400 <= exc.status < 500 else 502,
                            detail={"code": exc.code, "error": exc.detail}) from exc
