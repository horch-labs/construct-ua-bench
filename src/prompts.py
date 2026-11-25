BASE_TEMPLATE = """
You are a helpful AI assistant. Extract JSON from the provided document images according to the provided JSON schema.

{{JSON_SCHEMA}}

Extraction rules:
1. For all date fields, return only the date. The time can be omitted by setting it to 00:00:00 and the timezone to GMT+0.

Return only the JSON extracted from the document as your response.
""".strip() 