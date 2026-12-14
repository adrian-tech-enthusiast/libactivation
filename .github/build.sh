#!/usr/bin/sh

# Global Settings.
BASE_NAME='libactivation';
PROJECT_PATH=$(pwd);
CODE_SEARCH_PATHS="$PROJECT_PATH/include $PROJECT_PATH/tests"; # The subdirectories that will contain all you source files (*.h, *.hpp, *.c, *.cpp, etc.)
BUILD_PATH="$PROJECT_PATH/build"; # This is the subdirectory where the compiler will create the binary files and the final executable.
BIN_PATH="$PROJECT_PATH/bin";
APP_NAME="$BASE_NAME.app";
APP_FILE="$BUILD_PATH/$APP_NAME";
MARCH=${MARCH:-native};   # The gcc -march target; the release workflow sets x86-64-v2.

# Get the code files to compile.
HEADER_FILES_TO_COMPILE=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.h" -not -path '*/\.*' | sed 's/^\.\///g' | sort);
SOURCE_FILES_TO_COMPILE=$(find $CODE_SEARCH_PATHS -maxdepth 3 -type f -name "*.c" -not -path '*/\.*' | sed 's/^\.\///g' | sort);
FILES_TO_COMPILE="$HEADER_FILES_TO_COMPILE $SOURCE_FILES_TO_COMPILE";

# Go to the project folder.
cd $PROJECT_PATH;

# Clean up build and bin folder.
rm -rf $BUILD_PATH && mkdir -p $BUILD_PATH;
rm -rf $BIN_PATH && mkdir -p $BIN_PATH;

# Build the project.
cd $BUILD_PATH;

gcc -g -fpic -save-temps -Wall -Werror -pedantic-errors -o $APP_NAME $FILES_TO_COMPILE -lm;
if [ $? -ne 0 ]
then
  echo "Compile Failed!"
  exit 1
fi

# Give executable permissions to the APP.
if [ -f "$APP_FILE" ]; then
  chmod +w $APP_FILE;
fi

# Move executables and libraries files to the bin directory.
mv $APP_NAME $BIN_PATH;

# Build the shared and static libraries into the bin directory. The library is
# header-only, so both artifacts are stubs built from one empty translation
# unit: they export no library symbols, as the past releases shipped and as
# dependents link against.
STUB_SOURCE="$BUILD_PATH/stub.c";
STUB_OBJECT="$BUILD_PATH/stub.o";

# Write the empty translation unit.
echo '' > "$STUB_SOURCE";

# Build the shared library.
gcc -shared -march="$MARCH" -fpic -o "$BIN_PATH/$BASE_NAME.so" "$STUB_SOURCE";
if [ $? -ne 0 ]
then
  echo "Shared Library Compile Failed!"
  exit 1
fi

# Build the object of the static library.
gcc -c -march="$MARCH" -fpic -o "$STUB_OBJECT" "$STUB_SOURCE";
if [ $? -ne 0 ]
then
  echo "Static Library Compile Failed!"
  exit 1
fi

# Create the static library from the object with the ar tool.
ar rcs "$BIN_PATH/$BASE_NAME.a" "$STUB_OBJECT";
if [ $? -ne 0 ]
then
  echo "Static Library Archive Failed!"
  exit 1
fi