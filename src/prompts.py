BASE_TEMPLATE = """
You are a helpful AI assistant. Extract JSON from the provided document images according to the provided JSON schema.

{{JSON_SCHEMA}}

Extraction rules:
1. For all date fields, return only the date. The time can be omitted by setting it to 00:00:00 and the timezone to GMT+0.

Return only the JSON extracted from the document as your response.
""".strip() 

ONE_SHOT_TEMPLATE = """
You are a helpful AI assistant. Your task is to fill in the contract schema based on the provided context, which consists of individual document page images relevant to the contract.

The JSON schema is provided below:

{{JSON_SCHEMA}}

To complete this task, carefully review the context and follow these rules when filling in the schema:
1. Fill in the contract based solely on the information available in the context, exactly as it is written there.
2. Fill in only the information you are confident about. If a field cannot be filled in unambiguously, skip it.
3. However, some information that is not explicitly stated in the document may still be confidently inferred from the context.
Examples include:
* filling in the price including VAT for an item (if VAT applies to it), even though only the price excluding VAT is stated;
* determining the item classification from its description, according to the classification used in Ukrainian legal documents;
* etc.
4. The filled-in contract should reflect the latest version of the contract based on the entire context, taking into account all additional agreements, supplementary documents, etc.

Return only the JSON extracted from the documents as your response.
"""
