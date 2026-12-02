# Tools for GAIA questions 11 through 30

Add the missing capabilities one at a time on branch `add-gaia-tools`.
Question numbers use Level 1 validation dataset order, including attachments.

## Implementation checklist

- [x] **Basic web page reader**. `WebBrowseTool` accepts a URL and returns title,
  source URL, and readable HTML text using Requests and Beautiful Soup. It validates
  arguments and limits downloads. Available as the opt-in `web_browse` tool.

- [ ] **Read web pages** — questions 13, 14, 16, 18–20, and 29.
  Accept a URL and return readable text, page title, source URL, and links.
  Support bounded output and finding passages in long pages. Keep web search
  available for discovering sources.
- [ ] **Read PDFs** — support research sources for questions 13, 16, and 29
  when the relevant document is a PDF. Extract text with page numbers from
  local files and downloaded sources. Identify scanned PDFs that require OCR.
- [ ] **Read plain-text files** — question 23. Extend `file_reader` to read
  `.txt` files while preserving spaces and line breaks in the road diagram.
- [ ] **Read PowerPoint files** — question 25. Extend `file_reader` to extract
  `.pptx` text grouped by slide, including slide numbers and table text, so
  matching slides can be counted once each.
- [ ] **Read images** — questions 17 and 22. Add image content to the message
  model and provider serialization, and route local image attachments to a
  vision-capable endpoint. Preserve existing text and Office attachment flows.
  Verify both chessboard interpretation and fraction recognition.
- [ ] **Read YouTube transcripts** — question 27. Accept a video URL and return
  captions with timestamps. Report clearly when captions are unavailable.
- [ ] **Transcribe video audio** — fallback for question 27 when captions are
  unavailable. Return timestamped text and make transcription dependencies and
  any additional model configuration explicit.

## Optional follow-ups

- [ ] **Verify chess moves** — question 17. Accept a FEN position and use a
  chess engine to check legal moves and evaluate the proposed winning move.
  Image interpretation must establish the board position first.
- [ ] **Inspect rendered pages** — especially question 14. Add browser rendering
  or screenshots for flags and other visual details absent from extracted text.

## Integration and verification

- [ ] Register new tools in the agent factory and evaluation CLI where needed.
- [ ] Update attachment routing to select supported readers and identify
  unsupported formats explicitly.
- [ ] Document dependencies, credentials, configuration, and usage examples.
- [ ] Add focused tests for extraction fidelity, output limits, failure cases,
  and provider message serialization. Use fixtures without benchmark answers.
- [ ] Run small extraction and tool smoke checks before evaluating the batches.
- [ ] Add batch selection so questions 11–20 and 21–30 can run independently;
  the current `--top-n` option always starts at question 1.

## Existing capabilities

The agent already has arithmetic, web search, Word extraction, and Excel
extraction with cell coordinates and fill colours. Excel extraction supplies
the grid information needed for question 28; verify it with a representative
navigation fixture before adding another spreadsheet tool.
