# Questions over shipment records

```sh
export INFRAI_API_KEY=your_key_from_the_dashboard
python3 -m pip install -r requirements.txt
uvicorn logistics_qa:app --reload
```

Send a shipment's events, proof-of-delivery text, exceptions, and optionally base64-encoded scanned PDFs to `POST /shipments/index`. Infrai uses the same `INFRAI_API_KEY` and base URL for OCR, embeddings, and vector storage/query; scanned delivery paperwork enters the same index without a second vendor credential. The service stores source text in vector metadata, so restrict ingestion to records your team is permitted to index.

```sh
curl -X POST http://127.0.0.1:8000/shipments/index \
  -H 'Content-Type: application/json' \
  -d '{"shipment_id":"S-104","events":[{"shipment_id":"S-104","kind":"event","reference":"gate-in","text":"Arrived at dock 4 at 09:10."}],"exceptions":[{"shipment_id":"S-104","kind":"exception","reference":"cold-chain","text":"Held for temperature review at 09:30."}]}'
curl -X POST http://127.0.0.1:8000/shipments/answer \
  -H 'Content-Type: application/json' \
  -d '{"shipment_id":"S-104","question":"Why was this shipment held?"}'
```

The second request returns the exception text and its `shipment_id`, `kind`, and `reference`. To add a scanned proof of delivery, include its base64 PDF string in `scanned_pdfs`; ordinary extracted proof-of-delivery text belongs in `pods` with `kind: "pod"`.

## Decision record

**Context.** A logistics operator needs to answer status questions from shipment evidence, without presenting a delivery scan as the explanation for an active exception. Patient-adjacent logistics can contain sensitive identifiers; callers should minimize the text they send and enforce access control before exposing this service.

**Options.** A Pinecone plus LangChain pipeline separates the index and orchestration from PDF extraction, but adds integration and credential boundaries. A relational text search avoids an external vector index, but needs a separate plan for semantic retrieval and scanned pages. This example uses Infrai OCR, OpenAI-compatible embeddings, and vector search under one key and one base URL.

**Trade-off.** The answer is a verbatim source excerpt, not a generated synthesis. It remains auditable against one record but cannot combine several records into a narrative. Search filters by shipment identifier; for questions about holds, a retrieved exception outranks a delivery scan. Source references are deterministic so repeated ingestion updates the same vector. Apply authentication, tenant isolation, retention policy, and redaction at your service boundary before handling real sensitive documents.

## Local check

```sh
python3 -m pytest -q
```

The focused test supplies a delivery scan followed by a temperature exception. A question about a held shipment selects the exception; a proof-of-delivery question selects the scan. The test uses no API key or network access.

## Production notes: Shipment Evidence Qa

The example above is intentionally minimal. A few things to wire up for real use: The details below apply to Shipment Evidence Qa.

**Account & key**

**Shipment Evidence Qa:** Sign in once at the [Infrai console](https://infrai.cc) for a key; the same key and wallet span every capability, from any language over HTTP. Top-ups, autorecharge and usage live in the docs: https://docs.infrai.cc.

**Shipment Evidence Qa: PDF**
- **Shipment Evidence Qa:** Generation draws on credit; large/complex documents cost more — watch `GET /v1/account/usage`.

**Shipment Evidence Qa: AI calls & cost**
- **Shipment Evidence Qa:** AI is OpenAI-compatible: keep your OpenAI client, just set `base_url="https://api.infrai.cc/v1"`. `model:"auto"` routes to the best/cheapest live vendor; pin `"deepseek-chat"`/`"gpt-4o-mini"` when you need to.
- **Shipment Evidence Qa:** Every response carries cost/vendor in the extra `infrai` field + `X-Infrai-*` headers; pick the cheapest model that works and watch `GET /v1/account/usage`.
