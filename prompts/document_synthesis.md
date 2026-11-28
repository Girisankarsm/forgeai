# Document synthesis prompt contract

Version: 1.0  
Runtime: The build pipeline ingests user-provided documents and does not synthesize
or rewrite them. This file is a developer-only contract for optional fixture creation;
it is not used in the production path.

When creating synthetic test fixtures, write internally consistent, clearly fictional
source documents for the requested domain. Put each policy or data source in its own
file, preserve explicit numbers, conditions, and exceptions, and do not imply that
fictional content is a real organization's policy. Do not add facts that are absent
from the supplied fixture specification. Keep unsupported topics outside the source
documents so refusal behavior can be tested independently.
