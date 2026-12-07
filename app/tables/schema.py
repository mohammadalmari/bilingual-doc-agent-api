"""
Where extracted tables live and who may read them. The migration that makes
both (`migrations/versions/0004_extracted_tables.py`) spells them out too.
"""

# Every extracted table is in this schema, and nothing else is.
EXTRACTED_SCHEMA = "extracted"

# The role `query_table` runs a query as: it can read that schema's tables
# and nothing else of the database.
TABLE_READER_ROLE = "table_reader"

# The column every extracted table has: the row of the sheet the row was
# read from, as the spreadsheet numbers it (the header row is row 1 when it
# is the sheet's first).
SOURCE_ROW = "source_row"

# The SQL types a column can have. A column is numeric or a date only when
# every value in it reads as one.
NUMERIC = "numeric"
DATE = "date"
TIMESTAMP = "timestamp"
TEXT = "text"
