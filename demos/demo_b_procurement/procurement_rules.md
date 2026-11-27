# Ship Spares Procurement Rules & Procedures

## 1. Requisition & Approval Thresholds
- Requisitions under $1,000 USD require Chief Engineer approval only.
- Requisitions between $1,000 USD and $10,000 USD require Superintendent sign-off.
- Requisitions exceeding $10,000 USD require Technical Director authorization.

## 2. Emergency Freight Calculations
Emergency air freight surcharge adds 25% to the total item cost. Critical spares marked out of stock require expedite fees calculated as `$150 + (10% * unit_price)`.

## 3. Tool Usage Policy
Procurement assistants MUST use the `csv_lookup` tool to inspect current spare parts availability and unit prices, and MUST invoke the `calculator` tool to compute accurate totals, freight surcharges, and order volumes. Never calculate multi-item costs in prose without tool confirmation.
