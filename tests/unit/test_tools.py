"""Unit tests for safe calculator, CSV lookup, and tools."""

import asyncio
from pathlib import Path

import pytest

from forgeai.tools.calculator import CalculatorTool
from forgeai.tools.csv_lookup import CSVLookupTool
from forgeai.tools.current_date import CurrentDateTool


@pytest.mark.asyncio
async def test_calculator_basic_arithmetic():
    calc = CalculatorTool()
    res = await calc.execute(expression="10 + 20 * 3 - (5 / 2)")
    assert res.success
    assert res.output == 67.5


@pytest.mark.asyncio
async def test_calculator_power_and_unary():
    calc = CalculatorTool()
    res = await calc.execute(expression="-2 ** 3")
    assert res.success
    assert res.output == -8


@pytest.mark.asyncio
async def test_calculator_division_by_zero():
    calc = CalculatorTool()
    res = await calc.execute(expression="100 / 0")
    assert not res.success
    assert "division by zero" in res.error.lower()


@pytest.mark.asyncio
async def test_calculator_blocks_eval_and_calls():
    calc = CalculatorTool()
    # Attempting function call
    res1 = await calc.execute(expression="__import__('os').system('ls')")
    assert not res1.success
    assert "disallowed" in res1.error.lower() or "error" in res1.error.lower()

    # Attempting identifier lookup
    res2 = await calc.execute(expression="open('secret.txt')")
    assert not res2.success


@pytest.mark.asyncio
async def test_calculator_blocks_excessive_power():
    calc = CalculatorTool()
    res = await calc.execute(expression="2 ** 999999999999")
    assert not res.success
    assert "exponent too large" in res.error.lower()


@pytest.mark.asyncio
async def test_calculator_rejects_hostile_and_unbounded_expressions_quickly():
    calc = CalculatorTool()
    malicious = await calc.execute(expression="__import__('os').system('echo unsafe')")
    power = await asyncio.wait_for(calc.execute(expression="9**9**9"), timeout=1)
    division = await calc.execute(expression="1/0")
    oversized = await asyncio.wait_for(
        calc.execute(expression="1" * 50_000),
        timeout=1,
    )

    assert not malicious.success
    assert not power.success
    assert not division.success
    assert "division by zero" in division.error.lower()
    assert not oversized.success
    assert "length limit" in oversized.error.lower()


@pytest.mark.asyncio
async def test_csv_lookup_filters(tmp_path: Path):
    f = tmp_path / "inventory.csv"
    f.write_text("sku,name,price\nSKU-1,Valve,45.00\nSKU-2,Gasket,12.50\nSKU-3,Pump,250.00\n")
    tool = CSVLookupTool(default_csv_path=f)

    res = await tool.execute(query="Gasket", column="name")
    assert res.success
    assert len(res.output) == 1
    assert res.output[0]["sku"] == "SKU-2"
    assert res.output[0]["price"] == "12.50"


@pytest.mark.asyncio
async def test_current_date_returns_iso():
    tool = CurrentDateTool()
    res = await tool.execute()
    assert res.success
    assert "iso" in res.output
    assert "date" in res.output
    assert len(res.output["date"]) == 10  # YYYY-MM-DD
