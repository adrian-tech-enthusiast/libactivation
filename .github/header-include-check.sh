#!/bin/bash
#
# @file header-include-check.sh
# @brief Script to check that the public headers use angle-bracket includes.
#
# A quoted #include searches the directory of the including file and the
# quoted-include search paths first. gcc falls back to the system paths only
# after them, so a public header that includes a system header with quotes
# compiles by that fallback alone; a toolchain that resolves quoted includes
# against the search paths only does not find the header. This script fails on
# any quoted #include in the public headers under include/, so every include
# there keeps the angle-bracket form.
#
# @usage
# Run this script from the root of your project:
#   .github/header-include-check.sh;
#
# Global settings:
# - PROJECT_PATH: Root path of the project.
# - HEADER_SEARCH_PATH: The directory with the public headers.

# Determine the directory of the script.
SCRIPT_DIR=$(dirname "$(readlink -f "$0")");
# Root path of the project.
PROJECT_PATH=$(dirname "$SCRIPT_DIR");

# Global settings.
HEADER_SEARCH_PATH="$PROJECT_PATH/include";   # The directory with the public headers.

# Search the public headers for quoted includes.
quoted_include_lines=$(grep -nF '#include "' "$HEADER_SEARCH_PATH"/*.h);
grep_status=$?;
if [ "$grep_status" -gt 1 ]; then
  # The search itself failed, which is not the "no match" case.
  echo "Header Include Check Failed to Run!";
  exit 1;
fi;

# Report every quoted include and fail.
if [ -n "$quoted_include_lines" ]; then
  echo "Quoted includes in the public headers:";
  echo "$quoted_include_lines";
  echo "Header Include Check Failed!";
  exit 1;
fi;

# No quoted include: the check passes.
echo "Header Include Check Passed!";
exit 0;
