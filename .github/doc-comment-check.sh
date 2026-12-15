#!/bin/bash
#
# @file doc-comment-check.sh
# @brief Script to check the doc comments' spelling and the tanh formula.
#
# The tanh doc comment once gave its symmetric form's denominator as
# 1 - exp(-2*x); it is 1 + exp(-2*x), which is what the code computes. The
# word "pointer" was misspelled in seven doc comments. No runtime test
# catches a mistake in a comment, so this script fails on any occurrence of
# the misspelling in the sources, and on a doc comment or code that no
# longer reads the symmetric form the way the code computes it.
#
# @usage
# Run this script from the root of your project:
#   .github/doc-comment-check.sh;
#
# Global settings:
# - PROJECT_PATH: Root path of the project.
# - HEADER_PATH: The public header, with the tanh doc comment and its code.
# - POINTER_TYPO_FIRST and POINTER_TYPO_SECOND: The two parts of the
#   misspelled word the script searches for; the script builds the word
#   from them so the script does not contain it.
# - POINTER_TYPO: The misspelled word, built from the two parts.
# - EXPECTED_SYMMETRIC_FORM: The symmetric form the doc comment must state;
#   the code computes this form.
# - EXPECTED_NUMERATOR: The code's numerator of the symmetric form.
# - EXPECTED_DENOMINATOR: The code's denominator of the symmetric form.
# - EXPECTED_FORM_COUNT: The times the doc comment states the symmetric form.
# - EXPECTED_PRECISION_COUNT: The times the code computes the form's
#   numerator and denominator: the three precisions, double, float and long
#   double.

# Determine the directory of the script.
SCRIPT_DIR=$(dirname "$(readlink -f "$0")");
# Root path of the project.
PROJECT_PATH=$(dirname "$SCRIPT_DIR");

# Global settings.
HEADER_PATH="$PROJECT_PATH/include/activation.h";   # The header with the tanh doc comment and its code.
POINTER_TYPO_FIRST='point';   # The first part of the misspelled word.
POINTER_TYPO_SECOND='or';   # The second part of the misspelled word.
POINTER_TYPO="$POINTER_TYPO_FIRST$POINTER_TYPO_SECOND";   # The misspelled word, built from two parts so this script does not contain it; see the search step below.
EXPECTED_SYMMETRIC_FORM='tanh(x) = (1 - exp(-2*x)) / (1 + exp(-2*x))';   # The symmetric form, as the code computes it.
EXPECTED_NUMERATOR='numerator = 1 - exponential;';   # The code's numerator of the symmetric form.
EXPECTED_DENOMINATOR='denominator = 1 + exponential;';   # The code's denominator of the symmetric form.
EXPECTED_FORM_COUNT=1;   # The doc comment states the symmetric form once.
EXPECTED_PRECISION_COUNT=3;   # The three precisions of itanh: double, float, long double.

# Search the whole tree for the misspelling of "pointer". The .git/
# directory holds no sources, and build/ and bin/ hold generated files. The
# search word is built from two parts above, so this script does not contain
# the word and the search finds only real typos, never this checker.
typo_lines=$(grep -rn --exclude-dir=.git --exclude-dir=build --exclude-dir=bin "$POINTER_TYPO" "$PROJECT_PATH");
grep_status=$?;
if [ "$grep_status" -gt 1 ]; then
  # The search itself failed, which is not the "no match" case.
  echo "Doc Comment Check Failed to Run!";
  exit 1;
fi;

# Report every occurrence and fail.
if [ -n "$typo_lines" ]; then
  echo "The misspelling of 'pointer' ($POINTER_TYPO) appears in:";
  echo "$typo_lines";
  echo "Doc Comment Check Failed!";
  exit 1;
fi;

# Count how often the header states the symmetric form.
symmetric_form_count=$(grep -cF "$EXPECTED_SYMMETRIC_FORM" "$HEADER_PATH");
grep_status=$?;
if [ "$grep_status" -gt 1 ]; then
  # The count itself failed, which is not the "zero matches" case.
  echo "Doc Comment Check Failed to Run!";
  exit 1;
fi;

# The doc comment must state the symmetric form the expected number of times.
if [ "$symmetric_form_count" -ne "$EXPECTED_FORM_COUNT" ]; then
  echo "Doc Comment Check Failed: the doc comment states the symmetric form $symmetric_form_count times, expected $EXPECTED_FORM_COUNT!";
  exit 1;
fi;

# Count how often the code computes the form's numerator.
numerator_count=$(grep -cF "$EXPECTED_NUMERATOR" "$HEADER_PATH");
grep_status=$?;
if [ "$grep_status" -gt 1 ]; then
  # The count itself failed, which is not the "zero matches" case.
  echo "Doc Comment Check Failed to Run!";
  exit 1;
fi;

# The numerator must appear once per precision.
if [ "$numerator_count" -ne "$EXPECTED_PRECISION_COUNT" ]; then
  echo "Doc Comment Check Failed: the code computes the numerator $numerator_count times, expected $EXPECTED_PRECISION_COUNT!";
  exit 1;
fi;

# Count how often the code computes the form's denominator.
denominator_count=$(grep -cF "$EXPECTED_DENOMINATOR" "$HEADER_PATH");
grep_status=$?;
if [ "$grep_status" -gt 1 ]; then
  # The count itself failed, which is not the "zero matches" case.
  echo "Doc Comment Check Failed to Run!";
  exit 1;
fi;

# The denominator must appear once per precision.
if [ "$denominator_count" -ne "$EXPECTED_PRECISION_COUNT" ]; then
  echo "Doc Comment Check Failed: the code computes the denominator $denominator_count times, expected $EXPECTED_PRECISION_COUNT!";
  exit 1;
fi;

# No misspelling, and the comment's formula equals the code's: the check passes.
echo "Doc Comment Check Passed: no misspelling of 'pointer' in the sources, and the tanh symmetric form matches the code.";
exit 0;
