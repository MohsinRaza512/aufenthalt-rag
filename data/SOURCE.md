# Data source

`laws.jsonl` holds 391 paragraphs: AufenthG (193), AufenthV (116), BeschV (45), StAG (37).

- Built with `python -m aufenthalt_rag.ingest` from the Hugging Face dataset
  `yacy/YaCy-Pack_regula-common-web_bundestag_gesetze_20260329` (CC0), which copies gesetze-im-internet.de.
- Dataset date: 29 March 2026. Laws changed after that are not included.
- SHA-256 of the raw file: `7c7d64d3092f984a0fd49e14823e9175355e3647aa6d87237ac89685264c73cc`
- Left out: repealed paragraphs, chapter headings, and the annexes that only show form samples.
- The link in each record opens the current official text, which is the one that counts.
