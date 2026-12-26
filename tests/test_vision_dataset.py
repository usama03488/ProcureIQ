from procureiq.vision.dataset import load_documents


def test_documents_load_with_images_and_boxes(data_dir):
    documents = list(load_documents(data_dir))
    assert {d.document_type for d in documents} == {"quotation", "purchase_order", "invoice"}
    for d in documents:
        assert d.image_path.exists()
        assert {"supplier_name", "document_no", "document_date", "total"} <= d.fields.keys()
        for field in d.fields.values():
            x0, y0, x1, y1 = field.bbox
            assert 0 <= x0 < x1 <= d.width and 0 <= y0 < y1 <= d.height


def test_filters(data_dir):
    invoices = list(load_documents(data_dir, document_type="invoice"))
    assert invoices and all(d.document_type == "invoice" for d in invoices)
