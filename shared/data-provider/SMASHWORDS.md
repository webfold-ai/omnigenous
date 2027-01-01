# Importing an authorized Smashwords corpus

This Rust port follows the [CoreWeave category importer](https://github.com/coreweave/dataset-downloader/tree/cd6408a0f5d9b0cfc4eaf42e946f847c036aa219).
Confirm access, storage and training rights before running it. Use an
operator-owned directory. No authentication, DRM bypass or rate-limit
workarounds are supported.

```sh
cargo run -p peregrine-data-provider --bin smashwords-downloader -- \
  -id 1245 -pages 1 -pageitems 20 -format all -overwriteSource=false \
  -data_dir ./books > receipts.jsonl
```

Defaults follow the Go executable (1245, 7 pages, stride 20, txt, discard
EPUB, ./data). The stride controls page offsets. Only HTTPS on the original
host is allowed. Redirects and non-200 responses stop the run. Requests
are serial and paced. Each response has a 45 second timeout. Limits are
100 pages, stride 200, 200 links per listing, 2 MiB HTML and 32 MiB source.
The importer expects the upstream library-title, pageContentFull and format
title selectors. Selector drift or no matching books can cause failure.

The importer emits one JSON line per completed format with the book ID,
query-free source URL, SHA-256 digests, output names and text byte count.
Numeric IDs prevent filename collisions between titles. The all mode keeps
both text variants. Superdocuments walks the EPUB spine and emits Markdown
text. Set -overwriteSource=false to retain the original EPUB. Each file is
published individually. Identical files are reusable, conflicts stop the
run, and a failed run can leave completed files. Treat the manifest as
incomplete until exit status zero. Keep the manifest outside the corpus.

The library entry point smashwords::download supplies verified-length
response data to a synchronous sink. For direct Lorelake import, commit the
text under a source-specific key inside that sink and record the version
alongside the receipt. For already staged files use import_local_file.
The recorded digests identify the acquired data and do not authenticate
the publisher or establish licensing.
