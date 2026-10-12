"""Read-only, validating loaders for the inputs of the RF driver analysis.

Each loader checks the schema, the unit-relevant ranges and the row counts of
the file it reads and raises on anything unexpected. None of them writes.
"""
