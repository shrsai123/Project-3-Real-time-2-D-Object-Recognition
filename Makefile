CXX ?= g++
TARGET := threshold_or.exe
GUI_TARGET := object_recognition_gui.exe
EXPLORE_TARGET := explore_opencv_tools.exe
VARIANTS_TARGET := experiment_variants.exe
SOURCES := threshold_or.cpp
GUI_SOURCES := object_recognition_gui.cpp
EXPLORE_SOURCES := explore_opencv_tools.cpp
VARIANTS_SOURCES := experiment_variants.cpp
HEADERS := threshold_or.hpp object_recognition_gui.hpp explore_opencv_tools.hpp experiment_variants.hpp

CXXFLAGS := -std=c++17 -Wall -Wextra -O2
PKG_CFLAGS := $(shell pkg-config --cflags opencv4 2>NUL)

ifeq ($(strip $(PKG_CFLAGS)),)
OPENCV_CFLAGS ?= -IC:/msys64/mingw64/include/opencv4
else
OPENCV_CFLAGS ?= $(PKG_CFLAGS)
endif

OPENCV_LIBS ?= -LC:/msys64/mingw64/lib -lopencv_dnn -lopencv_objdetect -lopencv_features2d -lopencv_highgui -lopencv_videoio -lopencv_imgcodecs -lopencv_imgproc -lopencv_core

.PHONY: all clean run-samples

all: $(TARGET) $(GUI_TARGET) $(EXPLORE_TARGET) $(VARIANTS_TARGET)

$(TARGET): $(SOURCES) threshold_or.hpp
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -o $@ $(SOURCES) $(OPENCV_LIBS)

$(GUI_TARGET): $(GUI_SOURCES) object_recognition_gui.hpp
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -o $@ $(GUI_SOURCES) $(OPENCV_LIBS)

$(EXPLORE_TARGET): $(EXPLORE_SOURCES) explore_opencv_tools.hpp
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -o $@ $(EXPLORE_SOURCES) $(OPENCV_LIBS)

$(VARIANTS_TARGET): $(VARIANTS_SOURCES) experiment_variants.hpp
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -o $@ $(VARIANTS_SOURCES) $(OPENCV_LIBS)

run-samples: $(TARGET)
	set PATH=C:\msys64\mingw64\bin;C:\msys64\usr\bin;%PATH%&& .\$(TARGET) . --no-display

clean:
	del /Q $(TARGET) $(GUI_TARGET) $(EXPLORE_TARGET) $(VARIANTS_TARGET) 2>NUL || exit 0
