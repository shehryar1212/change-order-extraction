from change_order_pipeline.validation import _description_is_supported


def test_description_cannot_combine_support_from_unrelated_sentences():
    evidence = (
        "Install a new ceiling in the lobby. "
        "Repair damaged wiring in the basement."
    )
    description = (
        "Install a new ceiling and repair damaged wiring in the basement lobby."
    )

    assert not _description_is_supported(description, evidence)
