# Interactive intake demo

- **Model**: `qwen2.5:3b`
- **Answer source**: interactive CLI input (Enter accepts each default)
- **Question limit**: 5

## Questions and answers

No clarifying questions were needed for this brief and document set.

## Final requirements

# Agent Requirements: HR policies for Northwind Maritime shore staff
- **Audience**: Northwind Maritime shore staff
- **Tone**: clear, friendly

## Must Answer Topics
- annual leave entitlements
- sick leave entitlements
- parental leave entitlements
- travel and expense limits
- code of conduct rules

## Must Refuse Topics
- relocation
- visas
- legal advice

## Assumptions
- The assistant will have access to the latest versions of the policies (hr_conduct_policy.pdf, hr_expense_policy.pdf, hr_leave_policy.pdf)
- The assistant will be able to cite the specific policy it used for each answer
- The assistant will politely refuse any questions not covered by the policies

## Open Risks
- Grounding the assistant on the assumption that it will have access to the latest versions of the policies could lead to incorrect information if the policies have changed since the last update
- The assistant may not have the ability to provide legal advice, which could lead to potential legal issues if it were to provide such advice

## Intake dialogue
- **Answer source**: user
- **Question limit**: 5

