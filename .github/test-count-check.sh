#!/bin/bash
#
# @file test-count-check.sh
# @brief Script to check that the test app runs every row of its test tables.
#
# The ReLU test table holds eight rows, but its loop once ran while i < 7,
# so the last row never ran: the app printed 21 checks for the three ReLU
# functions where the table holds 24 (eight rows, three precisions). This
# script runs the test app, counts the checks it prints for the three ReLU
# functions, and fails on any count other than the expected one. It fails
# while a loop skips a row, and passes once every loop reads its bound from
# its table.
#
# @usage
# Build the test app first with .github/build.sh, then run this script from
# the root of your project:
#   .github/test-count-check.sh;
#
# Global settings:
# - BASE_NAME: Base name for the project.
# - PROJECT_PATH: Root path of the project.
# - EXPECTED_RELU_CHECKS: The checks the three ReLU functions must print:
#   the eight rows of the ReLU table times the three precisions.

# Determine the directory of the script.
SCRIPT_DIR=$(dirname "$(readlink -f "$0")");
# Root path of the project.
PROJECT_PATH=$(dirname "$SCRIPT_DIR");

# Global settings.
BASE_NAME='libactivation';   # Base name for the project.
EXPECTED_RELU_CHECKS=24;   # Eight ReLU table rows times the three precisions.

# The test app's path.
APP_PATH="$PROJECT_PATH/bin/$BASE_NAME.app";

# The test app must exist; build.sh builds it.
if [ ! -f "$APP_PATH" ]; then
  echo "Test Count Check Failed: $APP_PATH not found; run .github/build.sh first!";
  exit 1;
fi;

# Run the test app and keep its output and its exit status.
app_output=$("$APP_PATH");
app_status=$?;
if [ "$app_status" -ne 0 ]; then
  echo "Test Count Check Failed: the test app exited with status $app_status!";
  exit 1;
fi;

# Count the checks printed for the three ReLU functions: each check starts
# a line with the function's name, as irelu(x):.
relu_check_lines=$(printf '%s\n' "$app_output" | grep -cE '^(irelu|ireluf|irelul)\(');
grep_status=$?;
if [ "$grep_status" -gt 1 ]; then
  # The count itself failed, which is not the "zero matches" case.
  echo "Test Count Check Failed to Run!";
  exit 1;
fi;

# Fail on any count other than the expected one.
if [ "$relu_check_lines" -ne "$EXPECTED_RELU_CHECKS" ]; then
  echo "Test Count Check Failed: the app printed $relu_check_lines ReLU checks, expected $EXPECTED_RELU_CHECKS!";
  exit 1;
fi;

# Every row ran: the check passes.
echo "Test Count Check Passed: the app printed $relu_check_lines ReLU checks.";
exit 0;
