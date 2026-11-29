"""Unit tests for the two-step Tool Selection Validator.

Tests at least 8 brief/tool pairs covering accepted, rejected, and disqualified scenarios.
"""

from forgeai.core.models import Requirements, ToolRef
from forgeai.ingest.loaders import LoadedDocument
from forgeai.tools.registry import get_default_tool_registry
from forgeai.tools.validator import infer_required_tool_names, validate_tool_selection

REGISTRY = get_default_tool_registry()


def _run_val(
    brief: str, tool_name: str, justification: str = "", docs: list[LoadedDocument] | None = None
):
    req = Requirements(
        scope=brief,
        audience="users",
        tone="professional",
        must_answer_topics=[brief],
    )
    proposed = [
        ToolRef(
            name=tool_name,
            justification=justification or f"Needed for {tool_name}",
            requirement_ref="req-1",
        )
    ]
    return validate_tool_selection(brief, req, proposed, REGISTRY, documents=docs)


# 1. HR Policy Assistant + Weather Tool -> REJECTED (disqualified negative context)
def test_pair_1_hr_and_weather_rejected():
    brief = "An HR assistant that explains company employee benefits, leaves, and vacation rules."
    result = _run_val(brief, "http_api", "Check weather outside office")
    assert len(result.accepted) == 0
    assert len(result.rejected) == 1
    assert "disqualified" in result.rejected[0].reason.lower()


# 2. HR Policy Assistant + Calculator Tool -> REJECTED (no calculation evidence)
def test_pair_2_hr_and_calculator_rejected():
    brief = "An employee handbook assistant answering questions on remote work policies."
    result = _run_val(brief, "calculator", "Might do math")
    assert len(result.accepted) == 0
    assert len(result.rejected) == 1
    assert "rejected" in result.rejected[0].reason.lower()


# 3. Ship-spares procurement + Calculator Tool -> ACCEPTED (pricing and calculation needed)
def test_pair_3_spares_and_calculator_accepted():
    brief = "Ship-spares procurement assistant calculating totals and pricing discounts."
    result = _run_val(brief, "calculator", "Calculate order total prices and quantity discounts")
    assert len(result.accepted) == 1
    assert len(result.rejected) == 0
    assert result.accepted[0].name == "calculator"


# 4. Ship-spares procurement + CSV Lookup Tool -> ACCEPTED (tabular parts catalogue)
def test_pair_4_spares_and_csv_lookup_accepted():
    brief = "Ship-spares procurement agent matching parts in an inventory catalogue table."
    doc = LoadedDocument(
        filename="catalog.csv", content="part,price", doc_type="csv", size_bytes=100
    )
    result = _run_val(brief, "csv_lookup", "Look up part numbers and inventory rows", docs=[doc])
    assert len(result.accepted) == 1
    assert len(result.rejected) == 0
    assert result.accepted[0].name == "csv_lookup"


# 5. Ship-spares procurement + Weather Tool -> REJECTED (not justified)
def test_pair_5_spares_and_weather_rejected():
    brief = "Ship-spares procurement assistant for parts catalogue lookups and price quotes."
    result = _run_val(brief, "http_api", "Check sea weather")
    assert len(result.accepted) == 0
    assert len(result.rejected) == 1


# 6. Maritime Voyage Weather Agent + Weather Tool -> ACCEPTED (meteorology/forecast)
def test_pair_6_maritime_weather_accepted():
    brief = "Route planner assistant providing marine forecast and temperature observations."
    result = _run_val(brief, "http_api", "Query real-time weather forecasts")
    assert len(result.accepted) == 1
    assert len(result.rejected) == 0
    assert result.accepted[0].name == "http_api"


# 7. Contract Expiration Monitor + Current Date Tool -> ACCEPTED (relative timeline & today)
def test_pair_7_contract_expiry_and_current_date_accepted():
    brief = "Legal assistant monitoring contract deadline schedules and expiry dates against today."
    result = _run_val(
        brief, "current_date", "Determine days until contract expires from current date"
    )
    assert len(result.accepted) == 1
    assert len(result.rejected) == 0
    assert result.accepted[0].name == "current_date"


# 8. Customer Service FAQ Bot + Calculator Tool -> REJECTED (pure text questions)
def test_pair_8_faq_and_calculator_rejected():
    brief = "General FAQ bot answering common questions on operating hours and locations."
    result = _run_val(brief, "calculator", "Just in case numbers appear")
    assert len(result.accepted) == 0
    assert len(result.rejected) == 1


# 9. Nonexistent tool -> REJECTED (registry check)
def test_pair_9_nonexistent_tool_rejected():
    brief = "General assistant."
    result = _run_val(brief, "unregistered_magical_tool", "Help with magic")
    assert len(result.accepted) == 0
    assert len(result.rejected) == 1
    assert "does not exist in registry" in result.rejected[0].reason


# 10. HR Policy Assistant + Current Date Tool (Unjustified) -> REJECTED
def test_pair_10_hr_and_current_date_unjustified_rejected():
    brief = (
        "Shore-staff HR policy advisor for Meridian Marine Services. "
        "Answers leave entitlement, sick leave, and benefits."
    )
    result = _run_val(brief, "current_date", "May be needed for checking dates")
    assert len(result.accepted) == 0
    assert len(result.rejected) == 1
    assert "rejected" in result.rejected[0].reason.lower()


# 11. Ship-spares procurement + CSV Lookup + Calculator -> ACCEPTED (both tools justified)
def test_pair_11_ship_spares_csv_and_calculator_accepted():
    brief = (
        "Ship-spares procurement assistant for parts catalogue lookups "
        "and calculating total order prices and discounts."
    )
    doc = LoadedDocument(
        filename="spares.csv",
        content="part_id,desc,price\n101,pump,500.0",
        doc_type="csv",
        size_bytes=100,
    )
    req = Requirements(
        scope=brief,
        audience="procurement officers",
        tone="professional",
        must_answer_topics=[brief],
    )
    proposed = [
        ToolRef(
            name="csv_lookup", justification="Look up parts in catalogue", requirement_ref="req-1"
        ),
        ToolRef(
            name="calculator",
            justification="Calculate order totals and pricing",
            requirement_ref="req-2",
        ),
    ]
    result = validate_tool_selection(brief, req, proposed, REGISTRY, documents=[doc])
    assert len(result.accepted) == 2
    assert len(result.rejected) == 0
    names = {t.name for t in result.accepted}
    assert "csv_lookup" in names
    assert "calculator" in names


def test_ship_brief_and_catalogue_require_both_tools():
    brief = "Procurement agent for vessel spare parts with pricing and calculation"
    requirements = Requirements(
        scope=brief,
        audience="procurement team",
        tone="formal",
        must_answer_topics=[
            "procurement",
            "pricing",
            "calculation",
            "spares_catalogue.csv",
            "supplier_terms.md",
        ],
    )
    catalogue = LoadedDocument(
        filename="spares_catalogue.csv",
        content="part_id,unit_price_usd,stock_qty,lead_time_days",
        doc_type="csv",
        size_bytes=52,
    )

    assert infer_required_tool_names(requirements, [catalogue]) == [
        "csv_lookup",
        "calculator",
    ]


def test_hr_requirements_need_no_tools():
    requirements = Requirements(
        scope="HR policy assistant for employee leave and expenses",
        audience="employees",
        tone="concise",
        must_answer_topics=["annual leave", "expenses", "code of conduct"],
    )
    documents = [
        LoadedDocument(
            filename="leave_policy.md",
            content="",
            doc_type="md",
            size_bytes=0,
        )
    ]

    assert infer_required_tool_names(requirements, documents) == []


def test_text_only_faq_needs_no_tools():
    requirements = Requirements(
        scope="Text-only FAQ assistant for office services",
        audience="employees",
        tone="concise",
        must_answer_topics=["office hours", "building locations", "contact details"],
    )
    documents = [
        LoadedDocument(
            filename="faq.md",
            content="",
            doc_type="md",
            size_bytes=0,
        )
    ]

    assert infer_required_tool_names(requirements, documents) == []
