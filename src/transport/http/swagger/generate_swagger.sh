#!/usr/bin/env bash

cd "$(dirname "$0")" || exit

xxd -i -n swagger_index_html ../../../../docs/swagger/index.html swagger_index_html.cpp

# Normalize line endings so git autocrlf checkouts do not embed CRLF in the served document.
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
tr -d '\r' < ../../../../docs/swagger/openapi.yaml > "$tmp"
xxd -i -n swagger_openapi_yaml "$tmp" swagger_openapi_yaml.cpp

