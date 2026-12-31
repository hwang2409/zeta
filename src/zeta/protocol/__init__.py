"""Wire protocol types."""

# one serve JSON-RPC frame; the server and the remote observer share this bound.
MAX_FRAME_BYTES = 1_048_576

# Fidelity projects tool output string leaves at this UTF-8 byte ceiling.
TOOL_OUTPUT_MAX_BYTES = 8_000
