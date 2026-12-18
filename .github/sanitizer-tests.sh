#!/bin/bash
#
# @file sanitizer-tests.sh
# @brief Script to build the test app with the sanitizers and run it.
#
# This script compiles the library's code and its test app with
# AddressSanitizer, UBSan and LeakSanitizer, and runs the test app.
# LeakSanitizer runs automatically at exit with AddressSanitizer. The script
# fails on any sanitizer finding or on any test failure.
#
# @usage
# Run this script from the root of your project:
#   .github/sanitizer-tests.sh;
#
# Global settings:
# - BASE_NAME: Base name for the project.
# - PROJECT_PATH: Root path of the project.
# - MARCH: The gcc -march target.
# - SANITIZER_FLAGS: The sanitizers to build with; LeakSanitizer runs at exit
#   with AddressSanitizer, and -fno-sanitize-recover=all turns every finding
#   into a failure.
# - CODE_SEARCH_PATHS: Search paths for the library and test code.
# - BUILD_PATH: Build directory for this job.

# Determine the directory of the script.
SCRIPT_DIR=$(dirname "$(readlink -f "$0")");
# Root path of the project.
PROJECT_PATH=$(dirname "$SCRIPT_DIR");

# Global settings.
BASE_NAME='libactivation';   # Base name for the project.
MARCH=${MARCH:-x86-64-v2};   # The gcc -march target; portable, so the run does not depend on the machine's CPU.
SANITIZER_FLAGS='-fsanitize=address,undefined -fno-sanitize-recover=all';   # The sanitizers to build with.

# Search paths for library and test code.
CODE_SEARCH_PATHS="$PROJECT_PATH/include $PROJECT_PATH/tests";

# Build path for this job.
BUILD_PATH="$PROJECT_PATH/build/sanitizers";

# Clean up the build directory before the build.
rm -rf "$BUILD_PATH" && mkdir -p "$BUILD_PATH";

# Get the list of code files to compile.
header_files_to_compile=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.h" -not -path '*/\.*' | sort);
source_files_to_compile=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.c" -not -path '*/\.*' | sort);
files_to_compile="$header_files_to_compile $source_files_to_compile";

# Go to the build path, so the -save-temps files stay inside it.
cd "$BUILD_PATH" || exit;

# Compile the test app with the sanitizers.
gcc -march="$MARCH" -g -fpic -save-temps -Wall -Werror -std=c11 -pedantic-errors $SANITIZER_FLAGS -o "$BASE_NAME.app" $files_to_compile -lm;
if [ $? -ne 0 ]; then
  echo "Sanitizer Compile Failed!";
  exit 1;
fi;

# Run the test app under the sanitizers.
"$BUILD_PATH/$BASE_NAME.app";
if [ $? -ne 0 ]; then
  echo "Sanitizer Tests Failed!";
  exit 1;
fi;
