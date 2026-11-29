from forgeai.core.models import Requirements
from forgeai.core.topic_filter import filter_requirement_topics, is_meta_topic


def test_scope_instructions_are_not_document_topics():
    assert is_meta_topic("out-of-scope inquiries")
    assert is_meta_topic("anything the policies don't cover")
    assert not is_meta_topic("relocation allowance")


def test_filter_requirement_topics_removes_meta_instructions_from_both_lists():
    requirements = Requirements(
        scope="HR policy assistant",
        audience="employees",
        tone="professional",
        must_answer_topics=["annual leave", "out-of-scope inquiries"],
        must_refuse_topics=["legal advice", "anything the policies don't cover"],
    )

    filtered = filter_requirement_topics(requirements)

    assert filtered.must_answer_topics == ["annual leave"]
    assert filtered.must_refuse_topics == ["legal advice"]
