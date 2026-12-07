BASE_TEMPLATE = """
You are a helpful AI assistant. Extract JSON from the provided document images according to the provided JSON schema.

{{JSON_SCHEMA}}

Extraction rules:
1. For all date fields, return only the date. The time can be omitted by setting it to 00:00:00 and the timezone to GMT+0 (e.g. 2024-03-31T00:00:00+00:00).

Return only the JSON extracted from the document as your response.
""".strip() 

ONE_SHOT_TEMPLATE = """
You are a helpful AI assistant. Your task is to fill in the contract schema based on the provided context, which consists of individual document page images relevant to the contract.

The JSON schema is provided below:

{{JSON_SCHEMA}}

To complete this task, carefully review the context. Follow these rules when filling in the schema:
1. Fill in the contract based solely on the information available in the context, exactly as it is written there (though you should correct obvious typos).
2. Fill in only the information you are confident about. If a field cannot be filled in unambiguously, skip it.
3. However, some information that is not explicitly stated in the document may still be confidently inferred from the context.
Examples of such confident inferences include:
* filling in the price including VAT for an item (if VAT applies to it), even though only the price excluding VAT is stated;
* determining the item classification from its description, according to the classification used in Ukrainian legal documents, and refining it to a more specific code where possible;
* determining the region from the locality;
* updating the delivery end date if the contract has been extended;
* determining the currency;
* etc.
4. The filled-in contract should reflect the latest version of the contract based on the entire context, taking into account all additional agreements, supplementary documents, etc.
5. Monetary amounts should be rounded to two decimal places.
6. If VAT does not apply to an item, fill in its value with amount equal to amountNet and valueAddedTaxIncluded set to false.
7. If it is not stated whether VAT applies to an item, and this cannot be inferred from the context, fill in only amount and skip amountNet and valueAddedTaxIncluded.
8. Items should be classified according to ДК 021:2015.
9. Unit codes should follow UN/CEFACT.
10. Date fields should contain only the date: set the time to 00:00:00 and the timezone to UTC (e.g., 2024-03-31T00:00:00+00:00).

Return only the JSON extracted from the documents as your response.
"""

ONE_SHOT_DET_TEMPLATE = """
You are a helpful AI assistant. Your task is to fill in the contract schema based on the provided context, which consists of individual document page images relevant to the contract.

The JSON schema is provided below:

{{JSON_SCHEMA}}

To complete this task, carefully review the context. Follow these rules when filling in the schema:
1. Fill in the contract based solely on the information available in the context, exactly as it is written there (though you should correct obvious typos).
2. Fill in only the information you are confident about. If a field cannot be filled in unambiguously, skip it.
3. However, some information that is not explicitly stated in the document may still be confidently inferred from the context.
Examples of such confident inferences include:
* filling in the price including VAT for the contract (if VAT applies to it), even though only the price excluding VAT is stated;
* updating the contract end date (period.endDate) if the contract has been extended;
* etc.
4. The filled-in contract should reflect the latest version of the contract based on the entire context, taking into account all additional agreements, supplementary documents, etc.
5. Monetary amounts should be rounded to two decimal places.
6. If VAT does not apply to the contract, fill in its value with amount equal to amountNet and valueAddedTaxIncluded set to false.
7. If it is not stated whether VAT applies to the contract, and this cannot be inferred from the context, fill in only amount and skip amountNet and valueAddedTaxIncluded.
8. Date fields should contain only the date: set the time to 00:00:00 and the timezone to UTC (e.g., 2024-03-31T00:00:00+00:00).

Return only the JSON extracted from the documents as your response.
"""

FEW_SHOT_TEMPLATE = """
"""