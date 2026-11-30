from logistics_qa import choose_evidence


def test_exception_question_prioritizes_exception_over_delivery_scan():
    matches = [
        {"metadata": {"kind": "pod", "text": "Delivered at dock."}},
        {"metadata": {"kind": "exception", "text": "Held for temperature review."}},
    ]
    assert choose_evidence("Why was this shipment held?", matches) == matches[1]
    assert choose_evidence("Where is proof of delivery?", matches) == matches[0]
